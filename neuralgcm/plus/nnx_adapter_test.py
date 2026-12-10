"""Tests of `NnxAdapter` sharing rules."""

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import nnx_adapter
from terrax.core import typing


class _Embedding(nnx.Module):
  """Shared module with a parameter and a dynamic input."""

  def __init__(self):
    self.weight = nnx.Param(jnp.array(2.0))
    self.dynamic = typing.DynamicInput(jnp.zeros(()))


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


class _Pair(nnx.Module):

  def __init__(self, shared):
    self.a = nnx_adapter.NnxAdapter(_User(shared, 3.0))
    self.b = nnx_adapter.NnxAdapter(_User(shared, 5.0))


class NnxAdapterTest(absltest.TestCase):

  def test_shared_parameters_and_dynamic_inputs_are_allowed(self):
    pair = _Pair(_Embedding())
    nnx_adapter.check_no_shared_state([pair.a, pair.b])

  def test_shared_context_state_raises(self):
    pair = _Pair(_Stateful())
    with self.assertRaisesRegex(
        ValueError, "_User shares mutable state at 'shared/count' with _User"
    ):
      nnx_adapter.check_no_shared_state([pair.a, pair.b])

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
