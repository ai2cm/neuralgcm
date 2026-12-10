"""Tests for feature configuration."""

from absl.testing import absltest
import coordax as cx
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import test_utils
from terrax.core import module_utils
from terrax.core import orographies
from terrax.core import transforms


class FeatureSelectorTest(absltest.TestCase):

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown Feature type 'nope'"):
      features.FeatureSelector('nope', {})

  def test_unknown_option_raises(self):
    with self.assertRaisesRegex(Exception, 'sizee'):
      features.FeatureSelector('learned', {'sizee': 3})

  def test_feature_without_settings_rejects_options(self):
    features.FeatureSelector('latitude')
    with self.assertRaisesRegex(Exception, 'size'):
      features.FeatureSelector('latitude', {'size': 3})


class FeaturesTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.context = demo_test_utils.feature_context()
    cls.features = features.build_features(
        demo_test_utils.feature_configs(), cls.context
    )

  def test_output_keys_follow_names(self):
    shapes = self.context.state_shapes
    keys = {
        name: set(f.transform.output_shapes(shapes))
        for name, f in self.features.items()
    }
    self.assertEqual(
        keys['learned_surface_features'], {'learned_surface_features'}
    )
    self.assertEqual(keys['surface_embedding'], {'surface_embedding'})
    self.assertEqual(
        keys['cnn_embedding'], {f'cnn_embedding_{i}' for i in range(32)}
    )

  def test_normalized_keys(self):
    shapes = self.context.state_shapes
    grf = features.RandomFieldConfig().build_feature('grf', self.context)
    selected = {'grf': grf, 'cnn_embedding': self.features['cnn_embedding']}
    selected['lon_lat'] = self.features['lon_lat']
    keys = features.normalized_keys(selected, shapes)
    self.assertIn('grf', keys)
    self.assertTrue(
        set(self.features['cnn_embedding'].transform.output_shapes(shapes))
        <= keys
    )
    self.assertFalse(
        set(self.features['lon_lat'].transform.output_shapes(shapes)) & keys
    )

  def test_land_sea_mask_from_data(self):
    data = demo_test_utils.model_data()
    out = self.features['surface_covariates'].transform(
        demo_test_utils.prognostics()
    )
    expected = data.surface['land_sea_mask'].transpose('longitude', 'latitude')
    np.testing.assert_allclose(
        out['land_sea_mask'].data, expected.values, rtol=1e-6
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

  def test_select_unknown_raises(self):
    with self.assertRaisesRegex(ValueError, r"Physics reads features \['x'\]"):
      features.select(self.features, ['x'], 'Physics')

  def test_select_state_feature_without_state_raises(self):
    with self.assertRaisesRegex(ValueError, 'cnn_embedding'):
      features.select(
          self.features, ['lon_lat', 'cnn_embedding'], 'Corr', reads_state=False
      )

  def test_select_without_state(self):
    selected = features.select(
        self.features, ['lon_lat'], 'Corr', reads_state=False
    )
    self.assertEqual(list(selected), ['lon_lat'])


class DerivedSettingsTest(absltest.TestCase):

  def test_concat_dims(self):
    grids = demo_test_utils.grids()
    grid, levels = grids.model.lon_lat_grid, grids.levels
    sized = cx.SizedAxis('channel_axis', 3)
    shapes = {
        'a': cx.shape_struct_field(cx.coords.compose(levels, grid)),
        'b': cx.shape_struct_field(cx.coords.compose(sized, grid)),
        'c': cx.shape_struct_field(grid),
    }
    self.assertEqual(
        features.concat_dims(shapes),
        tuple(sorted(levels.dims + ('channel_axis',))),
    )
    self.assertEqual(features.concat_dims(shapes, (levels,)), ('channel_axis',))

  def test_stream_norm_skips_exact_keys(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    shapes = {
        k: cx.shape_struct_field(grid) for k in ('grf', 'grf_extra', 'x')
    }
    norm = features.stream_norm(shapes, (), skip={'grf'})
    self.assertIsInstance(norm, transforms.StreamNorm)
    self.assertEqual(
        set(norm.stream_norm.means.get_value()), {'grf_extra', 'x'}
    )


if __name__ == '__main__':
  absltest.main()
