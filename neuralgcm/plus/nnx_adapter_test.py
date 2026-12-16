"""Tests of `NnxAdapter` sharing rules."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import nnx_adapter
from terrax.core import orographies
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing


class _Embedding(nnx.Module):
  """Shared module with a parameter and a dynamic input."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))
    self.dynamic = typing.DynamicInput(jnp.zeros(()))


class _UnknownVariable(nnx.Variable):
  """A variable type the adapter has no knowledge of."""


class _Constants(nnx.Module):
  """Shared module with values set once when built."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))
    self.orography = orographies.OrographyVariable(jnp.ones(()))
    self.mask = transforms.TransformParams(jnp.ones(()))
    self.correlation = random_processes.RandomnessParam(jnp.ones(()))
    self.unknown = _UnknownVariable(jnp.ones(()))


class _Stateful(nnx.Module):
  """Shared module with state carried in contexts."""

  def __init__(self):
    self.count = typing.Diagnostic(jnp.zeros(()))


class _User(nnx.Module):

  def __init__(self, shared, factor):
    self.shared = shared
    self.factor = factor

  def __call__(self, x):
    return self.factor * self.shared.weight.get_value() * x


class _Remat(nnx.Module):
  """Module calling an nnx transform, which writes back its variables."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))

  def __call__(self, x):
    return nnx.remat(lambda m, x: m.weight.get_value() * x)(self, x)


class _Pair(nnx.Module):

  def __init__(self, shared):
    self.a = nnx_adapter.NnxAdapter(_User(shared, 3.0))
    self.b = nnx_adapter.NnxAdapter(_User(shared, 5.0))


class NnxAdapterTest(absltest.TestCase):

  def test_shared_parameters_and_dynamic_inputs_are_allowed(self):
    pair = _Pair(_Embedding())
    nnx_adapter.check_no_shared_state([pair.a.module, pair.b.module])

  def test_shared_constants_are_allowed(self):
    pair = _Pair(_Constants())
    nnx_adapter.check_no_shared_state([pair.a.module, pair.b.module])

  def test_changing_constants_raises(self):
    for name in ('weight', 'orography', 'mask', 'correlation', 'unknown'):
      with self.subTest(name):
        adapter = nnx_adapter.NnxAdapter(_Constants())

        def change(m, name=name):
          getattr(m, name).set_value(jnp.zeros(()))

        with self.assertRaisesRegex(ValueError, f'changed {name!r}'):
          adapter.apply(adapter.init_context(None), {}, change)

  def test_nnx_transforms_are_allowed_when_traced(self):
    adapter = nnx_adapter.NnxAdapter(_Remat())

    def call(adapter, x):
      context = adapter.init_context(None)
      output, _ = adapter.apply(context, {}, lambda m: m(x))
      return output

    x = jnp.ones(3)
    np.testing.assert_array_equal(nnx.jit(call)(adapter, x), call(adapter, x))

  def test_changing_constants_outside_apply_raises(self):
    class _AdvancesConstant(random_processes.RandomProcessModule):
      """A random process whose advance changes a constant."""

      def __init__(self):
        super().__init__(samplers={})
        self.unknown = _UnknownVariable(jnp.ones(()))

      def unconditional_sample(self, rng):
        del rng  # unused

      def advance(self):
        self.unknown.set_value(jnp.zeros(()))

      def state_values(self, coord: cx.Coordinate | None = None) -> cx.Field:
        raise NotImplementedError('Not sampled by this test.')

    adapter = nnx_adapter.NnxAdapter(_AdvancesConstant())
    context = adapter.init_context(cx.field(jax.random.key(0)))
    with self.assertRaisesRegex(ValueError, "changed 'unknown'"):
      adapter.advance(context)

  def test_context_holds_only_simulation_state(self):
    module = _Constants()
    # Adds variables of the kinds the context keeps and drops.
    module.count = typing.Diagnostic(jnp.zeros(()))  # pyrefly: ignore[missing-attribute]
    module.dynamic = typing.DynamicInput(jnp.zeros(()))  # pyrefly: ignore[missing-attribute]
    context = nnx_adapter.NnxAdapter(module).init_context(None)
    self.assertEqual(set(context.keys()), {'count'})

  def test_shared_normalization_is_allowed(self):
    pair = _Pair(transforms.StreamNorm({'x': cx.Scalar()}))
    nnx_adapter.check_no_shared_state([pair.a.module, pair.b.module])

  def test_collecting_normalization_statistics_updates_module(self):
    inputs = {'x': cx.field(jnp.array(3.0))}

    def call(adapter):
      adapter.apply(adapter.init_context(None), {}, lambda m: m(inputs))

    for name, run in (('eager', call), ('jit', nnx.jit(call))):
      with self.subTest(name):
        norm = transforms.StreamNorm({'x': cx.Scalar()}, update_stats=True)
        adapter = nnx_adapter.NnxAdapter(norm)
        run(adapter)
        run(adapter)
        stats = norm.stream_norm
        self.assertEqual(stats.counters.get_value()['x'].data, 2)
        self.assertEqual(stats.means.get_value()['x'].data, 3.0)

  def test_changing_normalization_statistics_raises(self):
    norm = transforms.StreamNorm({'x': cx.Scalar()})
    adapter = nnx_adapter.NnxAdapter(norm)

    def change(m):
      m.stream_norm.means.set_value({'x': cx.field(jnp.ones(()))})

    with self.assertRaisesRegex(ValueError, 'changed'):
      adapter.apply(adapter.init_context(None), {}, change)

  def test_changing_constants_under_jit_is_dropped(self):
    # Pins a known limitation: traced values cannot be checked for changes,
    # so a jitted call changing a constant neither raises nor keeps it.
    adapter = nnx_adapter.NnxAdapter(_Constants())

    def change(adapter):
      def set_zero(m):
        m.orography.set_value(jnp.zeros(()))

      adapter.apply(adapter.init_context(None), {}, set_zero)

    nnx.jit(change)(adapter)
    np.testing.assert_array_equal(
        # NnxAdapter.module is typed nnx.Module; here it is _Constants.
        adapter.module.orography.get_value(),  # pyrefly: ignore[missing-attribute]
        jnp.ones(()),
    )

  def test_shared_context_state_raises(self):
    pair = _Pair(_Stateful())
    with self.assertRaisesRegex(
        ValueError, "_User shares mutable state at 'shared/count' with _User"
    ):
      nnx_adapter.check_no_shared_state([pair.a.module, pair.b.module])

  def test_shared_parameter_gradient_sums_uses(self):
    pair = _Pair(_Embedding())

    def loss(pair):
      total = 0.0
      for adapter in (pair.a, pair.b):
        y, _ = adapter.apply(adapter.init_context(None), {}, lambda m: m(1.0))
        total += y
      return total

    grads = nnx.grad(loss)(pair)
    # The shared weight appears once, with the gradients of both uses.
    [grad] = jax.tree.leaves(grads)
    np.testing.assert_allclose(grad, 3.0 + 5.0)


if __name__ == '__main__':
  absltest.main()
