"""Tests for learned physics configuration."""

from absl.testing import absltest
import coordax as cx
import dacite
import jax
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import dycore
from neuralgcm.plus import features
from neuralgcm.plus import learned_physics
from neuralgcm.plus import networks


def _demo_config() -> learned_physics.LearnedPhysicsConfig:
  return learned_physics.LearnedPhysicsConfig(
      network=networks.NetworkSelector(**demo_test_utils.EPD_384),
      tendency_scales='physics_tendency',
      features=demo_test_utils.DEFAULT_FEATURES
      + ['cnn_embedding', 'surface_embedding'],
      randomness={'advance_grf': features.RandomFieldConfig()},
      filter=dycore.ModalFilterConfig('4 minutes', 10, 0.4),
  )


class LearnedPhysicsConfigTest(absltest.TestCase):

  def test_matches_demo(self):
    reference = demo_test_utils.reference_model().learned_physics
    parts = demo_test_utils.feature_parts()
    built = features.build_features(demo_test_utils.feature_configs(), parts)
    physics = _demo_config().build(built, parts)

    demo_test_utils.randomize_statistics(reference)
    demo_test_utils.init_random_processes(reference)
    forcings = demo_test_utils.forcings()
    demo_test_utils.set_forcings(reference, forcings)
    demo_test_utils.copy_state(
        reference, physics, demo_test_utils.learned_physics_path
    )
    rng = cx.field(jax.random.key(0))
    states = features.initial_random_states(physics.randomness, rng)
    samples = features.random_samples(physics.randomness, states)

    inputs = demo_test_utils.prognostics()
    expected = reference(inputs)
    forcing_values = features.sliced_forcings(
        physics.forcing_reads, forcings, inputs['time']
    )
    actual = physics(inputs, forcing_values, samples)
    self.assertEqual(set(actual), set(expected))
    for k in expected:
      with self.subTest(k):
        self.assertTrue(np.any(expected[k].data != 0))
        np.testing.assert_array_equal(actual[k].data, expected[k].data)

  def test_from_dict(self):
    config = dacite.from_dict(
        learned_physics.LearnedPhysicsConfig,
        {
            'network': demo_test_utils.EPD_384,
            'tendency_scales': 'physics_tendency',
            'features': ['lon_lat'],
            'randomness': {'grf': {'n_fields': 4}},
            'filter': {
                'timescale': '4 minutes',
                'order': 10,
                'cutoff': 0.4,
            },
        },
        config=dacite.Config(strict=True),
    )
    self.assertEqual(config.randomness['grf'].n_fields, 4)
    self.assertIsInstance(config.network.network, networks.EpdConfig)

  def test_duplicate_feature_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['grf'\] twice"):
      learned_physics.LearnedPhysicsConfig(
          network=networks.NetworkSelector(**demo_test_utils.EPD_384),
          tendency_scales='physics_tendency',
          features=['grf'],
          randomness={'grf': features.RandomFieldConfig()},
      )

  def test_reserved_feature_name_raises(self):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      learned_physics.LearnedPhysicsConfig(
          network=networks.NetworkSelector(**demo_test_utils.EPD_384),
          tendency_scales='physics_tendency',
          features=['prognostics'],
      )

  def test_unknown_feature_raises(self):
    parts = demo_test_utils.feature_parts()
    config = learned_physics.LearnedPhysicsConfig(
        network=networks.NetworkSelector(**demo_test_utils.EPD_384),
        tendency_scales='physics_tendency',
        features=['missing'],
    )
    with self.assertRaisesRegex(ValueError, r"\['missing'\] that are not"):
      config.build({}, parts)

  def test_unknown_scale_table_raises(self):
    parts = demo_test_utils.feature_parts()
    config = learned_physics.LearnedPhysicsConfig(
        network=networks.NetworkSelector(**demo_test_utils.EPD_384),
        tendency_scales='missing',
    )
    with self.assertRaisesRegex(ValueError, 'not in the model data'):
      config.build({}, parts)


if __name__ == '__main__':
  absltest.main()
