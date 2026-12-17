"""Tests for feature configuration."""

from absl.testing import absltest
import dacite
import coordax as cx
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import test_utils
from terrax.core import contexts
from terrax.core import module_utils
from terrax.core import orographies
from terrax.core import transforms


def _output_keys(
    feature: features.Feature, shapes: contexts.Inputs
) -> set[str]:
  return set(
      contexts.output_shapes_with_context(
          feature.transform, shapes.fields, shapes.context
      )
  )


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


class RandomFieldConfigTest(absltest.TestCase):

  def test_reversed_time_range_raises(self):
    with self.assertRaisesRegex(ValueError, 'exceeds max_time_hours'):
      features.RandomFieldConfig(min_time_hours=10, max_time_hours=1)

  def test_reversed_length_range_raises(self):
    with self.assertRaisesRegex(ValueError, 'exceeds max_length_km'):
      features.RandomFieldConfig(min_length_km=10, max_length_km=1)

  def test_no_fields_raises(self):
    with self.assertRaisesRegex(ValueError, r"'n_fields': 0"):
      features.RandomFieldConfig(n_fields=0)


class FeaturesTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.parts = demo_test_utils.feature_parts()
    cls.features = features.build_features(
        demo_test_utils.feature_configs(), cls.parts
    )

  def test_output_keys_follow_names(self):
    # A feature reading its context is given the shapes of the context too.
    shapes = features.input_shapes(self.parts.state_shapes, self.features)
    keys = {name: _output_keys(f, shapes) for name, f in self.features.items()}
    self.assertEqual(
        keys['learned_surface_features'], {'learned_surface_features'}
    )
    self.assertEqual(keys['surface_embedding'], {'surface_embedding'})
    self.assertEqual(
        keys['cnn_embedding'], {f'cnn_embedding_{i}' for i in range(32)}
    )

  def test_normalized_keys(self):
    randomness = features.build_randomness(
        {'grf': features.RandomFieldConfig()}, self.parts
    )
    grf = features.randomness_feature('grf', randomness['grf'])
    selected = {'grf': grf, 'cnn_embedding': self.features['cnn_embedding']}
    selected['lon_lat'] = self.features['lon_lat']
    shapes = features.input_shapes(self.parts.state_shapes, selected)
    keys = features.normalized_keys(selected, shapes)
    self.assertIn('grf', keys)
    self.assertTrue(
        _output_keys(self.features['cnn_embedding'], shapes) <= keys
    )
    self.assertFalse(_output_keys(self.features['lon_lat'], shapes) & keys)

  def test_land_sea_mask_from_data(self):
    data = demo_test_utils.model_data()
    out = self.features['surface_covariates'].transform(
        demo_test_utils.prognostics()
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
    actual = self.parts.nodal_orography.orography.get_value()
    self.assertTrue(np.any(actual != 0))
    np.testing.assert_array_equal(actual, reference.orography.get_value())

  def test_features_match_demo(self):
    reference = demo_test_utils.reference_model().learned_physics
    reference = reference.features_transform.transforms[0].feature_modules
    demo_names = {v: k for k, v in demo_test_utils.FEATURE_RENAMES.items()}
    built = features.build_features(
        demo_test_utils.feature_configs(), demo_test_utils.feature_parts(seed=1)
    )
    inputs = demo_test_utils.prognostics()
    for name, feature in built.items():
      with self.subTest(name):
        expected_module = nnx.clone(reference[demo_names.get(name, name)])
        demo_test_utils.randomize_statistics(expected_module)
        # Forcing features read their context; the reference's hold a slice.
        demo_test_utils.copy_state(
            expected_module,
            feature.transform,
            ignore=('dynamic_input_module',),
        )
        demo_test_utils.set_forcings(expected_module)
        context = demo_test_utils.context(feature.transform, inputs)
        self.assertEqual(
            jax.tree.structure(context),
            jax.tree.structure(feature.context_shapes),
        )
        expected = expected_module(inputs)
        actual = contexts.call_with_context(feature.transform, inputs, context)
        self.assertEqual(set(actual), set(expected))
        for k in expected:
          np.testing.assert_array_equal(
              actual[k].data, expected[k].data, err_msg=k
          )

  def test_select_duplicate_raises(self):
    with self.assertRaisesRegex(ValueError, r"lists features \['lon_lat'\]"):
      features.select(self.features, ['lon_lat', 'lon_lat'], 'Physics')

  def test_shared_module_is_built_once(self):
    surface_embedding = self.features['surface_embedding'].transform
    self.assertIs(
        # Typed as a Transform; here it is a terrax embedding transform.
        surface_embedding.land_sea_mask_transform,  # pyrefly: ignore[missing-attribute]
        self.features['surface_covariates'].transform,
    )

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
    self.assertEqual(features.concat_dims(shapes, levels), ('channel_axis',))

  def test_stream_norm_skips_exact_keys(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    shapes = {k: cx.shape_struct_field(grid) for k in ('grf', 'grf_extra', 'x')}
    norm = features.stream_norm(shapes, (), skip={'grf'})
    self.assertIsInstance(norm, transforms.StreamNorm)
    self.assertEqual(
        set(norm.stream_norm.means.get_value()), {'grf_extra', 'x'}
    )


if __name__ == '__main__':
  absltest.main()
