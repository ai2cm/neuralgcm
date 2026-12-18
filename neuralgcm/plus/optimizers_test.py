"""Tests for `optimizers` and the Muon option of `train.OptimizerConfig`."""

import collections
from typing import Any

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import optimizers
from neuralgcm.plus import train
import optax


def _is_number(x):
  return x is None or isinstance(x, optax.contrib.MuonDimensionNumbers)


def _muon_kernels(params) -> collections.Counter:
  """Counts the (shape, dimension numbers) of parameters Muon updates."""
  numbers = jax.tree.leaves(
      optimizers.muon_dimension_numbers(params), is_leaf=_is_number
  )
  return collections.Counter(
      (x.shape, n)
      for x, n in zip(jax.tree.leaves(params), numbers, strict=True)
      if n is not None
  )


def _params():
  # Shapes and names as in the demo model at TL63.
  return {
      'tower': {
          'encode': {
              'kernel': nnx.Param(
                  jnp.linspace(-1.0, 1.0, 628 * 384).reshape(628, 384)
              ),
              'bias': nnx.Param(jnp.zeros(384)),
          },
          'decode': {
              'kernel': nnx.Param(jnp.ones((384, 7))),
              'bias': nnx.Param(jnp.zeros(7)),
          },
      },
      'cnn': {
          'kernel': nnx.Param(jnp.ones((5, 64, 32))),
          'bias': nnx.Param(jnp.zeros((32, 1))),
      },
      'orography': {'correction': nnx.Param(jnp.ones((126, 64)))},
      'grf': {'_raw_corr_length': nnx.Param(jnp.ones((20, 1)))},
  }


class MuonDimensionNumbersTest(absltest.TestCase):

  def test_matches_legacy_demo_model(self):
    # The demo model of terrax's trainer, which the rule was written for, and
    # the plus model of configs/demo.yaml with its state.
    reference = demo_test_utils.reference_model()
    model = demo_test_utils.plus_model(reference)
    expected = _muon_kernels(nnx.state(reference, nnx.Param))
    actual = _muon_kernels(nnx.state(model, nnx.Param))
    self.assertEqual(actual, expected)
    shapes = {shape for shape, _ in actual}
    # Dense kernels of the EPD networks and the CNN's convolution kernels.
    self.assertContainsSubset({(384, 384), (5, 64, 64), (5, 5, 64)}, shapes)

  def test_takes_large_kernels_only(self):
    numbers = optimizers.muon_dimension_numbers(_params())
    leaves = jax.tree_util.tree_leaves_with_path(numbers, is_leaf=_is_number)
    muon = {jax.tree_util.keystr(path) for path, n in leaves if n is not None}
    self.assertEqual(
        muon, {"['tower']['encode']['kernel'].value", "['cnn']['kernel'].value"}
    )


class MuonOptimizerConfigTest(absltest.TestCase):

  def _config(self, **changes: Any) -> train.OptimizerConfig:
    defaults: dict[str, Any] = {
        'type': 'muon',
        'learning_rate': 5e-4,
        'muon_learning_rate': 1e-3,
        'decay': train.LearningRateDecayConfig(
            transition_begin=2, transition_steps=4, decay_rate=0.5
        ),
    }
    return train.OptimizerConfig(**(defaults | changes))

  def test_matches_optax_muon(self):
    config = self._config()
    schedule = lambda lr: optax.exponential_decay(
        lr, transition_steps=4, transition_begin=2, decay_rate=0.5
    )
    expected = optax.contrib.muon(
        learning_rate=schedule(1e-3),
        adam_learning_rate=schedule(5e-4),
        beta=0.95,
        ns_steps=5,
        eps=1e-6,
        nesterov=False,
        adam_b1=0.9,
        adam_b2=0.95,
        muon_weight_dimension_numbers=optimizers.muon_dimension_numbers,
        consistent_rms=0.2,
    )
    adam = optax.chain(
        optax.scale_by_adam(b1=0.9, b2=0.95, eps=1e-6),
        optax.scale_by_learning_rate(schedule(5e-4)),
    )
    optimizer = config.build()
    params = _params()
    grads = jax.tree.map(lambda x: jnp.sin(3.0 * x + 1.0), params)
    state = optimizer.init(params)
    expected_state = expected.init(params)
    adam_state = adam.init(params)
    # Steps before and after the decay begins.
    for _ in range(4):
      updates, state = optimizer.update(grads, state, params)
      expected_updates, expected_state = expected.update(
          grads, expected_state, params
      )
      adam_updates, adam_state = adam.update(grads, adam_state, params)
      jax.tree.map(np.testing.assert_array_equal, updates, expected_updates)
      # Parameters Muon does not update get Adam's updates.
      for path in (
          ('tower', 'decode', 'kernel'),
          ('tower', 'encode', 'bias'),
          ('orography', 'correction'),
          ('grf', '_raw_corr_length'),
      ):
        get = lambda tree, path=path: _get(tree, path).get_value()
        np.testing.assert_allclose(get(updates), get(adam_updates), rtol=1e-6)
      encode = ('tower', 'encode', 'kernel')
      self.assertFalse(
          np.allclose(
              _get(updates, encode).get_value(),
              _get(adam_updates, encode).get_value(),
          )
      )

  def test_muon_learning_rate_only_with_muon(self):
    with self.assertRaisesRegex(ValueError, 'muon_learning_rate'):
      self._config(muon_learning_rate=None)
    with self.assertRaisesRegex(ValueError, 'muon_learning_rate'):
      self._config(type='adam')

  def test_invalid_type_raises(self):
    with self.assertRaisesRegex(ValueError, 'adam or muon'):
      self._config(type='sgd')

  def test_max_grad_norm_clips_global_norm(self):
    params = _params()
    small = jax.tree.map(lambda x: 1e-3 * jnp.sin(3.0 * x + 1.0), params)
    norm = float(optax.global_norm(small))
    max_norm = 2 * norm
    # A first gradient 10 times the clipping norm, then one under it.
    grads = [jax.tree.map(lambda g: 20 * g, small), small]
    for optimizer_type in ('muon', 'adam'):
      with self.subTest(optimizer_type):
        changes: dict[str, Any] = {'type': optimizer_type}
        if optimizer_type == 'adam':
          changes['muon_learning_rate'] = None
        clipped = self._config(max_grad_norm=max_norm, **changes).build()
        base = self._config(**changes).build()
        # Clipping keeps no state, so checkpoints of either restore into the
        # other.
        self.assertEqual(
            jax.tree.structure(jax.tree.leaves(clipped.init(params))),
            jax.tree.structure(jax.tree.leaves(base.init(params))),
        )
        state = clipped.init(params)
        expected_state = unclipped_state = base.init(params)
        for g in grads:
          updates, state = clipped.update(g, state, params)
          scale = min(1.0, max_norm / float(optax.global_norm(g)))
          expected, expected_state = base.update(
              jax.tree.map(lambda x, s=scale: s * x, g), expected_state, params
          )
          unclipped, unclipped_state = base.update(g, unclipped_state, params)
          # The two ways of scaling the gradient round differently, which
          # Muon's Newton-Schulz iterations amplify to 4e-6 of the update's
          # norm, and up to 80% of single tiny elements.
          difference = optax.global_norm(
              jax.tree.map(lambda a, b: a - b, updates, expected)
          )
          self.assertLess(
              float(difference), 1e-4 * float(optax.global_norm(expected))
          )
        # The clipped first gradient weighs less in the moving averages, so
        # the second update differs from the unclipped optimizer's.
        self.assertGreater(
            float(
                optax.global_norm(
                    # `grads` is not empty, so the loop set both.
                    jax.tree.map(lambda a, b: a - b, updates, unclipped)  # pyrefly: ignore[unbound-name]
                )
            ),
            0.1 * float(optax.global_norm(unclipped)),
        )

  def test_max_grad_norm_must_be_positive(self):
    with self.assertRaisesRegex(ValueError, 'max_grad_norm'):
      self._config(max_grad_norm=0.0)


def _get(tree, path):
  for key in path:
    tree = tree[key]
  return tree


if __name__ == '__main__':
  absltest.main()
