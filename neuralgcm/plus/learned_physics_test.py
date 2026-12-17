"""Tests for learned physics configuration."""

from absl.testing import absltest
import dacite
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import dycore
from neuralgcm.plus import features
from neuralgcm.plus import learned_physics
from neuralgcm.plus import networks
from terrax.core import contexts

_PREFIX = ('features_transform', 'transforms', 0, 'feature_modules')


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
    randomness = _demo_config().build_randomness(parts)
    physics = _demo_config().build(built, parts, randomness)

    demo_test_utils.randomize_statistics(reference)
    demo_test_utils.init_random_processes(reference)
    demo_test_utils.set_forcings(reference)
    # The demo's land/sea mask instance is shared by the surface covariates
    # and the surface embedding, so nnx lists it under the path sorting first.
    demo_test_utils.copy_state(
        reference,
        physics,
        demo_test_utils.FEATURE_RENAMES | {'randomness': 'advance_grf'},
        aliases={
            _PREFIX
            + (
                'surface_embedding',
                'land_sea_mask_transform',
                'features',
                'land_sea_mask',
            ): _PREFIX + ('surface_covariates', 'features', 'land_sea_mask'),
        },
        # Learned physics reads forcings and its random field from its context.
        ignore=('dynamic_input_module', 'advance_grf'),
    )
    demo_test_utils.copy_random_process(reference, randomness['advance_grf'])

    inputs = demo_test_utils.prognostics()
    expected = reference(inputs)
    context = demo_test_utils.context(physics, inputs, randomness)
    self.assertEqual(
        set(context.dynamic_inputs[demo_test_utils.OCEAN_KEY]),
        {'sea_surface_temperature', 'sea_ice_cover'},
    )
    actual = physics.call_with_inputs(contexts.Inputs(inputs, context)).fields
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
      config.build({}, parts, {})

  def test_unknown_scale_table_raises(self):
    parts = demo_test_utils.feature_parts()
    config = learned_physics.LearnedPhysicsConfig(
        network=networks.NetworkSelector(**demo_test_utils.EPD_384),
        tendency_scales='missing',
    )
    with self.assertRaisesRegex(ValueError, 'not in the model data'):
      config.build({}, parts, {})


if __name__ == '__main__':
  absltest.main()
