"""Tests for optimizers."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
from ngcm_tools import optimizers
import numpy as np
import optax


def _close_f32(actual, desired):
  np.testing.assert_allclose(actual, desired, rtol=1e-6)


class ScaleByAdamWithClippingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.params = {'w': jnp.ones((3, 2)), 'b': jnp.zeros(2)}
    self.kwargs = dict(b1=0.9, b2=0.95, eps=1e-6)

  def test_state_is_adams(self):
    clipped = optimizers.scale_by_adam_with_clipping(1.0, **self.kwargs).init(
        self.params
    )
    plain = optax.scale_by_adam(**self.kwargs).init(self.params)
    self.assertEqual(jax.tree.structure(clipped), jax.tree.structure(plain))

  def test_matches_clip_then_adam(self):
    grads = {'w': jnp.full((3, 2), 5.0), 'b': jnp.array([-3.0, 4.0])}
    ours = optimizers.scale_by_adam_with_clipping(2.0, **self.kwargs)
    reference = optax.chain(
        optax.clip_by_global_norm(2.0), optax.scale_by_adam(**self.kwargs)
    )
    ours_state = ours.init(self.params)
    reference_state = reference.init(self.params)
    for _ in range(3):
      ours_updates, ours_state = ours.update(grads, ours_state, self.params)
      reference_updates, reference_state = reference.update(
          grads, reference_state, self.params
      )
      # float32: the fused clip may round differently from optax's chain.
      jax.tree.map(_close_f32, ours_updates, reference_updates)
    jax.tree.map(_close_f32, ours_state, reference_state[1])

  def test_leaves_small_gradients_alone(self):
    grads = {'w': jnp.full((3, 2), 0.1), 'b': jnp.array([0.1, -0.1])}
    ours = optimizers.scale_by_adam_with_clipping(100.0, **self.kwargs)
    plain = optax.scale_by_adam(**self.kwargs)
    ours_updates, _ = ours.update(grads, ours.init(self.params), self.params)
    plain_updates, _ = plain.update(grads, plain.init(self.params), self.params)
    jax.tree.map(np.testing.assert_allclose, ours_updates, plain_updates)


def _model_like_params():
  # shapes and names as in neuralgcm's TL63 demo config
  return {
      'tower': {
          'encode': {
              'kernel': {'value': jnp.ones((628, 384))},
              'bias': {'value': jnp.zeros(384)},
          },
          'decode': {
              'kernel': {'value': jnp.ones((384, 7))},
              'bias': {'value': jnp.zeros(7)},
          },
      },
      'cnn': {
          'kernel': {'value': jnp.ones((5, 64, 32))},
          'bias': {'value': jnp.zeros((32, 1))},
      },
      'cnn_first': {'kernel': {'value': jnp.ones((5, 5, 64))}},
      'orography': {'correction': {'value': jnp.ones((126, 64))}},
      'grf': {'_raw_corr_length': {'value': jnp.ones((20, 1))}},
      'learned_surface_features': {'value': jnp.ones((8, 128, 64))},
  }


class MuonTest(absltest.TestCase):

  def test_muon_takes_large_dense_and_conv_kernels_only(self):
    numbers = optimizers.muon_dimension_numbers(_model_like_params())
    leaves, _ = jax.tree_util.tree_flatten_with_path(
        numbers,
        is_leaf=lambda x: x is None
        or isinstance(x, optax.contrib.MuonDimensionNumbers),
    )
    muon = {jax.tree_util.keystr(path) for path, n in leaves if n is not None}
    self.assertEqual(
        muon,
        {
            "['tower']['encode']['kernel']['value']",
            "['cnn']['kernel']['value']",
            "['cnn_first']['kernel']['value']",
        },
    )

  def test_other_parameters_get_plain_adam(self):
    params = _model_like_params()
    grads = jax.tree.map(lambda x: jnp.full_like(x, 0.3), params)
    muon = optimizers.muon(
        learning_rate=1e-3, adam_learning_rate=1e-3, b1=0.9, b2=0.95, eps=1e-6
    )
    adam = optax.chain(
        optax.scale_by_adam(b1=0.9, b2=0.95, eps=1e-6),
        optax.scale_by_learning_rate(1e-3),
    )
    muon_state, adam_state = muon.init(params), adam.init(params)
    for _ in range(2):
      muon_updates, muon_state = muon.update(grads, muon_state, params)
      adam_updates, adam_state = adam.update(grads, adam_state, params)
    for name in ('orography', 'grf', 'learned_surface_features'):
      jax.tree.map(
          np.testing.assert_allclose, muon_updates[name], adam_updates[name]
      )
    np.testing.assert_allclose(
        muon_updates['tower']['decode']['kernel']['value'],
        adam_updates['tower']['decode']['kernel']['value'],
    )
    # Muon's update of a kernel is not Adam's
    self.assertFalse(
        np.allclose(
            muon_updates['tower']['encode']['kernel']['value'],
            adam_updates['tower']['encode']['kernel']['value'],
        )
    )


class WithFinalLinearDecayTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # still falling at the decay's start, so a decay from the schedule's first
    # value would show
    self.schedule = optax.exponential_decay(
        init_value=1.0, transition_steps=10, decay_rate=0.5
    )
    self.decayed = optimizers.with_final_linear_decay(
        self.schedule, start=10, end=20
    )

  def test_keeps_the_schedule_before_start(self):
    for step in (0, 5, 9):
      self.assertEqual(self.decayed(step), self.schedule(step))

  def test_decays_linearly_from_the_value_at_start_to_zero(self):
    at_start = self.schedule(10)
    np.testing.assert_allclose(self.decayed(10), at_start)
    np.testing.assert_allclose(self.decayed(15), at_start / 2)
    np.testing.assert_allclose(self.decayed(18), at_start / 5)
    for step in (20, 21, 100):
      self.assertEqual(self.decayed(step), 0.0)

  def test_state_is_unchanged(self):
    params = {'w': jnp.ones((3, 2)), 'b': jnp.zeros(2)}
    plain = optax.chain(
        optax.scale_by_adam(), optax.scale_by_learning_rate(self.schedule)
    )
    decayed = optax.chain(
        optax.scale_by_adam(), optax.scale_by_learning_rate(self.decayed)
    )
    self.assertEqual(
        jax.tree.structure(decayed.init(params)),
        jax.tree.structure(plain.init(params)),
    )

  def test_refuses_steps_out_of_order(self):
    for start, end in ((10, 10), (20, 10), (-1, 10)):
      with self.assertRaisesRegex(ValueError, f'start={start}, end={end}'):
        optimizers.with_final_linear_decay(self.schedule, start, end)


if __name__ == '__main__':
  absltest.main()
