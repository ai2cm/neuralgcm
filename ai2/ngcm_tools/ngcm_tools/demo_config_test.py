"""Tests for the demo config's extra overrides."""

from absl.testing import absltest
import fiddle as fdl
import jax
import jax.numpy as jnp
from ngcm_tools import demo_config
import numpy as np

_START, _END = 20_000, 25_000
_MUON = {
    'learning_rate': 5e-4,
    'lr_warmup_steps': 2000,
    'muon_learning_rate': 1e-3,
}
_ADAM = {'learning_rate': 5e-4, 'lr_warmup_steps': 2000}


def _optimizer(overrides):
  config = demo_config.build_config(
      'unused', *demo_config.split_overrides(overrides)
  )
  return fdl.build(config.optimization_config.optimizer)


def _update(optimizer, step):
  """`optimizer`'s update from a state whose step counts are `step`.

  The update is of a kernel (Muon's) and a bias.
  """
  params = {
      'kernel': jnp.linspace(-1.0, 1.0, 32 * 24).reshape(32, 24),
      'bias': jnp.linspace(0.5, 1.0, 24),
  }
  grads = jax.tree.map(lambda p: jnp.cos(3 * p), params)
  state = jax.tree_util.tree_map_with_path(
      lambda path, x: jnp.full_like(x, step)
      if path[-1] == jax.tree_util.GetAttrKey('count')
      else x,
      optimizer.init(params),
  )
  updates, _ = optimizer.update(grads, state, params)
  return updates


class LrFinalDecayTest(absltest.TestCase):

  def _check_decay(self, overrides):
    plain = _optimizer(overrides)
    decayed = _optimizer({**overrides, 'lr_final_decay_steps': [_START, _END]})
    plain_at_start = _update(plain, _START)
    for name, value in plain_at_start.items():
      with self.subTest(name):
        np.testing.assert_array_equal(
            _update(decayed, _START - 1000)[name],
            _update(plain, _START - 1000)[name],
        )
        np.testing.assert_allclose(
            _update(decayed, _START)[name], value, rtol=1e-6
        )
        midpoint = (_START + _END) // 2
        np.testing.assert_allclose(
            _update(decayed, midpoint)[name], value / 2, rtol=1e-5
        )
        self.assertTrue(np.any(value != 0))
        for step in (_END, _END + 1000):
          np.testing.assert_array_equal(_update(decayed, step)[name], 0.0)

  def test_decays_muon_and_its_adam(self):
    self._check_decay(_MUON)

  def test_decays_adam(self):
    self._check_decay(_ADAM)

  def test_keeps_the_optimizer_state(self):
    params = {'kernel': jnp.ones((32, 24)), 'bias': jnp.zeros(24)}
    for overrides in (_MUON, _ADAM):
      plain = _optimizer(overrides)
      decayed = _optimizer(
          {**overrides, 'lr_final_decay_steps': [_START, _END]}
      )
      self.assertEqual(
          jax.tree.structure(decayed.init(params)),
          jax.tree.structure(plain.init(params)),
      )

  def test_refuses_a_decay_without_two_steps(self):
    with self.assertRaisesRegex(ValueError, r'\(20000,\)'):
      demo_config.split_overrides({'lr_final_decay_steps': [_START]})


class SplitOverridesTest(absltest.TestCase):

  def test_refuses_to_set_the_stores(self):
    with self.assertRaisesRegex(ValueError, 'pressure_era5_path'):
      demo_config.split_overrides({'pressure_era5_path': 'gs://elsewhere'})

  def test_refuses_clipping_with_muon(self):
    with self.assertRaisesRegex(ValueError, 'grad_clip_norm'):
      demo_config.split_overrides(
          {'grad_clip_norm': 1.0, 'muon_learning_rate': 1e-3}
      )


if __name__ == '__main__':
  absltest.main()
