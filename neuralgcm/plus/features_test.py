"""Tests for feature configuration."""

from absl.testing import absltest
import dacite
from flax import nnx
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import test_utils
from terrax.core import module_utils
from terrax.core import orographies


class FeatureSelectorTest(absltest.TestCase):

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown Feature type 'nope'"):
      features.FeatureSelector('nope', {})

  def test_unknown_option_raises(self):
    with self.assertRaisesRegex(dacite.UnexpectedDataError, 'sizee'):
      features.FeatureSelector('learned', {'sizee': 3})

  def test_non_positive_size_raises(self):
    with self.assertRaisesRegex(ValueError, r"'size': 0"):
      features.FeatureSelector('learned', {'size': 0})


class FeaturesTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.context = demo_test_utils.build_context()
    cls.features = features.build_features(
        demo_test_utils.feature_configs(), cls.context
    )

  def test_output_keys_follow_names(self):
    shapes = self.context.state_shapes
    keys = {
        name: set(_output_shapes(f, shapes))
        for name, f in self.features.items()
    }
    self.assertEqual(
        keys['learned_surface_features'], {'learned_surface_features'}
    )
    self.assertEqual(keys['surface_embedding'], {'surface_embedding'})
    self.assertEqual(
        keys['cnn_embedding'], {f'cnn_embedding_{i}' for i in range(32)}
    )

  def test_land_sea_mask_from_data(self):
    data = demo_test_utils.model_data()
    out = self.features['surface_covariates'].compute(
        demo_test_utils.prognostics(), {}, {}
    )
    expected = data.surface['land_sea_mask'].transpose('longitude', 'latitude')
    np.testing.assert_allclose(
        np.asarray(out['land_sea_mask'].data), expected.values, rtol=1e-6
    )

  def test_nodal_orography_matches_calibrated_demo(self):
    reference = module_utils.retrieve_subclass_modules(
        demo_test_utils.reference_model().learned_physics,
        orographies.Orography,
    )
    self.assertLen(reference, 1)
    reference = reference[0]
    reference.update_from_xarray(
        test_utils.orography_dataset(
            demo_test_utils.grids().model.lon_lat_grid
        ),
        sim_units=test_utils.SIM_UNITS,
    )
    actual = self.context.nodal_orography.orography.get_value()
    self.assertTrue(np.any(actual != 0))
    np.testing.assert_array_equal(actual, reference.orography.get_value())

  def test_features_match_demo(self):
    reference = demo_test_utils.reference_model().learned_physics
    reference = reference.features_transform.transforms[0].feature_modules
    plus_names = demo_test_utils.FEATURE_RENAMES
    demo_names = {plus_names[k]: k for k in reference if k in plus_names}
    built = features.build_features(
        demo_test_utils.feature_configs(), demo_test_utils.build_context(seed=1)
    )
    inputs = demo_test_utils.prognostics()
    forcings = demo_test_utils.forcings()
    for name, feature in built.items():
      with self.subTest(name):
        expected_module = nnx.clone(reference[demo_names.get(name, name)])
        demo_test_utils.randomize_statistics(expected_module)
        demo_test_utils.copy_state(
            expected_module, feature.compute, lambda p: ('transform', *p)
        )
        demo_test_utils.set_forcings(expected_module, forcings)
        expected = expected_module(inputs)
        forcing_values = forcings_lib.sliced_forcings(
            feature.forcing_reads, forcings, inputs['time']
        )
        actual = feature.compute(inputs, forcing_values, {})
        self.assertEqual(set(actual), set(expected))
        for k in expected:
          np.testing.assert_array_equal(
              actual[k].data, expected[k].data, err_msg=k
          )

  def test_shared_module_is_built_once(self):
    # Typed as computes and transforms; here they are an inputs feature of
    # a terrax embedding transform, and an inputs feature.
    surface_embedding = self.features['surface_embedding'].compute.transform  # pyrefly: ignore[missing-attribute]
    self.assertIs(
        surface_embedding.land_sea_mask_transform,
        self.features['surface_covariates'].compute.transform,  # pyrefly: ignore[missing-attribute]
    )


def _output_shapes(feature: features.Feature, shapes):
  """Shapes of the fields of `feature` for inputs of `shapes`."""
  call = lambda module, *args: module(*args)
  forcing_shapes = forcings_lib.forcing_shapes(feature.forcing_reads)
  return nnx.eval_shape(call, feature.compute, shapes, forcing_shapes, {})


if __name__ == '__main__':
  absltest.main()
