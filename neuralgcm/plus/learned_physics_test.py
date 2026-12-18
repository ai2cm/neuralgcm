"""Tests for learned physics configuration."""

from absl.testing import absltest
import coordax as cx
import dacite
import jax
import numpy as np
from neuralgcm.plus import components
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import dycore
from neuralgcm.plus import features
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import learned_physics
from neuralgcm.plus import networks
from neuralgcm.plus import random_fields


def _config(**overrides) -> learned_physics.LearnedPhysicsConfig:
  kwargs = {
      'network': networks.NetworkSelector(**demo_test_utils.EPD_384),
      'tendency_scales': 'physics_tendency',
  }
  return learned_physics.LearnedPhysicsConfig(**(kwargs | overrides))


def _demo_config() -> learned_physics.LearnedPhysicsConfig:
  return _config(
      features=components.ComponentFeaturesConfig(
          names=demo_test_utils.DEFAULT_FEATURE_NAMES
          + ['cnn_embedding', 'surface_embedding'],
          random_fields=['advance_grf'],
      ),
      filter=dycore.ModalFilterConfig('4 minutes', 10, 0.4),
  )


class LearnedPhysicsConfigTest(absltest.TestCase):

  def test_matches_demo(self):
    reference = demo_test_utils.reference_model().learned_physics
    context = demo_test_utils.build_context(
        random_fields={'advance_grf': random_fields.RandomFieldConfig()}
    )
    built = features.build_features(demo_test_utils.feature_configs(), context)
    physics = _demo_config().build(built, context)

    demo_test_utils.randomize_statistics(reference)
    demo_test_utils.init_random_processes(reference)
    forcings = demo_test_utils.forcings()
    demo_test_utils.set_forcings(reference, forcings)
    demo_test_utils.copy_state(
        reference, physics, demo_test_utils.learned_physics_path
    )
    demo_test_utils.copy_random_process(
        reference, context.random_fields['advance_grf']
    )
    rng = cx.field(jax.random.key(0))
    states = random_fields.initial_random_states(context.random_fields, rng)
    samples = random_fields.random_samples(context.random_fields, states)

    inputs = demo_test_utils.prognostics()
    expected = reference(inputs)
    forcing_values = forcings_lib.sliced_forcings(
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
            'features': {'names': ['lon_lat'], 'random_fields': ['grf']},
            'filter': {
                'timescale': '4 minutes',
                'order': 10,
                'cutoff': 0.4,
            },
        },
        config=dacite.Config(strict=True),
    )
    self.assertEqual(config.features.random_fields, ['grf'])
    self.assertIsInstance(config.network.network, networks.EpdConfig)

  def test_reserved_feature_name_raises(self):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      _config(
          features=components.ComponentFeaturesConfig(names=['prognostics'])
      )

  def test_reserved_random_field_name_raises(self):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      _config(
          features=components.ComponentFeaturesConfig(
              random_fields=['prognostics']
          )
      )

  def test_unknown_feature_raises(self):
    context = demo_test_utils.build_context()
    config = _config(
        features=components.ComponentFeaturesConfig(names=['missing'])
    )
    with self.assertRaisesRegex(ValueError, r"\['missing'\] that are not"):
      config.build({}, context)

  def test_unknown_random_field_raises(self):
    context = demo_test_utils.build_context()
    config = _config(
        features=components.ComponentFeaturesConfig(random_fields=['missing'])
    )
    with self.assertRaisesRegex(
        ValueError, r"random fields \['missing'\] that are not"
    ):
      config.build({}, context)

  def test_unknown_scale_table_raises(self):
    context = demo_test_utils.build_context()
    with self.assertRaisesRegex(ValueError, 'not in the model data'):
      _config(tendency_scales='missing').build({}, context)


if __name__ == '__main__':
  absltest.main()
