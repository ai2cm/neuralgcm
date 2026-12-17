"""Tests of explicit simulation state of stateful nnx modules."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import simulation_state
from terrax.core import orographies
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing


class _UnknownVariable(nnx.Variable):
  """A variable type `simulation_state` has no knowledge of."""


class _Constants(nnx.Module):
  """Module with values set once when built."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))
    self.orography = orographies.OrographyVariable(jnp.ones(()))
    self.mask = transforms.TransformParams(jnp.ones(()))
    self.correlation = random_processes.RandomnessParam(jnp.ones(()))
    self.unknown = _UnknownVariable(jnp.ones(()))


class _Counter(nnx.Module):
  """Module counting its calls in simulation state."""

  def __init__(self):
    self.count = typing.Diagnostic(jnp.zeros(()))

  def __call__(self):
    self.count.set_value(self.count.get_value() + 1)


class _Pair(nnx.Module):
  """Two readers of one counter, and a writer."""

  def __init__(self):
    self.counter = _Counter()
    self.readers = nnx.List([_Reader(self.counter), _Reader(self.counter)])
    self.weight = nnx.Param(jnp.array(2.0))


class _Reader(nnx.Module):

  def __init__(self, counter):
    self.counter = counter

  def __call__(self):
    return self.counter.count.get_value()


class _Holder(nnx.Module):
  """Reader of the weight of constants it may share with other holders."""

  def __init__(self, constants):
    self.constants = constants

  def __call__(self):
    return self.constants.weight.get_value()


class _Remat(nnx.Module):
  """Module calling an nnx transform, which writes back its variables."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))

  def __call__(self, x):
    return nnx.remat(lambda m, x: m.weight.get_value() * x)(self, x)


def _bind(module):
  return simulation_state.bind(
      module, simulation_state.simulation_state(module)
  )


class SimulationStateTest(absltest.TestCase):

  def test_state_holds_only_simulation_state(self):
    module = _Constants()
    # Adds variables of the kinds the state keeps and drops.
    module.count = typing.Diagnostic(jnp.zeros(()))  # pyrefly: ignore[missing-attribute]
    module.dynamic = typing.DynamicInput(jnp.zeros(()))  # pyrefly: ignore[missing-attribute]
    state = simulation_state.simulation_state(module)
    self.assertEqual(set(state.keys()), {'count'})

  def test_calls_on_copy_leave_module_unchanged(self):
    counter = _Counter()
    bound = _bind(counter)
    bound()
    state = simulation_state.state_after_call(counter, bound)
    self.assertEqual(state['count'], 1)
    self.assertEqual(counter.count.get_value(), 0)

  def test_modules_sharing_state_see_each_others_updates(self):
    pair = _Pair()
    bound = _bind(pair)
    bound.counter()
    self.assertEqual([reader() for reader in bound.readers], [1, 1])
    # The shared state is carried once, and stays shared when bound again.
    state = simulation_state.state_after_call(pair, bound)
    self.assertLen(jax.tree.leaves(state), 1)
    rebound = simulation_state.bind(pair, state)
    rebound.counter()
    self.assertEqual([reader() for reader in rebound.readers], [2, 2])

  def test_changing_constants_raises(self):
    for name in ('weight', 'orography', 'mask', 'correlation', 'unknown'):
      with self.subTest(name):
        module = _Constants()
        bound = _bind(module)
        getattr(bound, name).set_value(jnp.zeros(()))
        with self.assertRaisesRegex(ValueError, f'changed {name!r}'):
          simulation_state.state_after_call(module, bound)

  def test_changing_dynamic_inputs_is_allowed(self):
    module = _Constants()
    module.dynamic = typing.DynamicInput(jnp.zeros(()))  # pyrefly: ignore[missing-attribute]
    bound = _bind(module)
    bound.dynamic.set_value(jnp.ones(()))
    simulation_state.state_after_call(module, bound)
    self.assertEqual(module.dynamic.get_value(), 0)  # pyrefly: ignore[missing-attribute]

  def test_nnx_transforms_are_allowed_when_traced(self):
    def call(module, x):
      bound = _bind(module)
      output = bound(x)
      simulation_state.state_after_call(module, bound)
      return output

    module = _Remat()
    x = jnp.ones(3)
    np.testing.assert_array_equal(nnx.jit(call)(module, x), call(module, x))

  def test_collecting_normalization_statistics_updates_module(self):
    inputs = {'x': cx.field(jnp.array(3.0))}

    def call(module):
      bound = _bind(module)
      bound(inputs)
      simulation_state.state_after_call(module, bound)

    for name, run in (('eager', call), ('jit', nnx.jit(call))):
      with self.subTest(name):
        norm = transforms.StreamNorm({'x': cx.Scalar()}, update_stats=True)
        run(norm)
        run(norm)
        stats = norm.stream_norm
        self.assertEqual(stats.counters.get_value()['x'].data, 2)
        self.assertEqual(stats.means.get_value()['x'].data, 3.0)

  def test_changing_normalization_statistics_raises(self):
    norm = transforms.StreamNorm({'x': cx.Scalar()})
    bound = _bind(norm)
    bound.stream_norm.means.set_value({'x': cx.field(jnp.ones(()))})
    with self.assertRaisesRegex(ValueError, 'changed'):
      simulation_state.state_after_call(norm, bound)

  def test_changing_constants_under_jit_is_dropped(self):
    # Pins a known limitation: traced values cannot be checked for changes,
    # so a jitted call changing a constant neither raises nor keeps it.
    module = _Constants()

    def change(module):
      bound = _bind(module)
      bound.orography.set_value(jnp.zeros(()))
      simulation_state.state_after_call(module, bound)

    nnx.jit(change)(module)
    np.testing.assert_array_equal(module.orography.get_value(), jnp.ones(()))

  def test_shared_parameter_gradient_sums_uses(self):
    shared = _Constants()
    holders = nnx.List([_Holder(shared), _Holder(shared)])

    def loss(holders):
      first, second = _bind(holders)
      return 3.0 * first() + 5.0 * second()

    grads = nnx.grad(loss, argnums=nnx.DiffState(0, nnx.Param))(holders)
    [grad] = jax.tree.leaves(grads)
    np.testing.assert_allclose(grad, 3.0 + 5.0)


if __name__ == '__main__':
  absltest.main()
