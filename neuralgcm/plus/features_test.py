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
from terrax.core import module_utils
from terrax.core import orographies
from terrax.core import transforms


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
    shapes = self.parts.state_shapes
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

  def test_normalized_keys(self):
    shapes = self.parts.state_shapes
    component = _component_features(
        self.features,
        self.parts,
        names=['cnn_embedding', 'lon_lat'],
        randomness={'grf': features.RandomFieldConfig(n_fields=2)},
    )
    keys = component.normalized_keys(shapes)
    self.assertIn('grf', keys)
    self.assertTrue(
        set(_output_shapes(self.features['cnn_embedding'], shapes)) <= keys
    )
    self.assertFalse(
        set(_output_shapes(self.features['lon_lat'], shapes)) & keys
    )
    self.assertNotIn('prognostics', keys)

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
    actual = self.parts.nodal_orography.orography.get_value()
    self.assertTrue(np.any(actual != 0))
    np.testing.assert_array_equal(actual, reference.orography.get_value())

  def test_features_match_demo(self):
    reference = demo_test_utils.reference_model().learned_physics
    reference = reference.features_transform.transforms[0].feature_modules
    plus_names = demo_test_utils.FEATURE_RENAMES
    demo_names = {plus_names[k]: k for k in reference if k in plus_names}
    built = features.build_features(
        demo_test_utils.feature_configs(), demo_test_utils.feature_parts(seed=1)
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
        forcing_values = features.sliced_forcings(
            feature.forcing_reads, forcings, inputs['time']
        )
        actual = feature.compute(inputs, forcing_values, {})
        self.assertEqual(set(actual), set(expected))
        for k in expected:
          np.testing.assert_array_equal(
              actual[k].data, expected[k].data, err_msg=k
          )

  def test_select_duplicate_raises(self):
    with self.assertRaisesRegex(ValueError, r"lists features \['lon_lat'\]"):
      features.select(
          self.features, ['lon_lat', 'lon_lat'], 'Physics', reads_state=True
      )

  def test_shared_module_is_built_once(self):
    # Typed as computes and transforms; here they are an inputs feature of
    # a terrax embedding transform, and an inputs feature.
    surface_embedding = self.features['surface_embedding'].compute.transform  # pyrefly: ignore[missing-attribute]
    self.assertIs(
        surface_embedding.land_sea_mask_transform,
        self.features['surface_covariates'].compute.transform,  # pyrefly: ignore[missing-attribute]
    )

  def test_select_unknown_raises(self):
    with self.assertRaisesRegex(ValueError, r"Physics reads features \['x'\]"):
      features.select(self.features, ['x'], 'Physics', reads_state=True)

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

  def test_unknown_shared_randomness_raises(self):
    with self.assertRaisesRegex(ValueError, r"shared randomness \['x'\]"):
      _component_features(
          self.features, self.parts, names=[], shared_randomness=['x']
      )

  def test_feature_name_used_twice_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['lon_lat'\] are used twice"):
      _component_features(
          self.features,
          self.parts,
          names=['lon_lat'],
          randomness={'lon_lat': features.RandomFieldConfig(n_fields=2)},
      )

  def test_samples_are_features(self):
    parts = demo_test_utils.feature_parts(
        shared_randomness={'shared': features.RandomFieldConfig(n_fields=3)}
    )
    component = _component_features(
        self.features,
        parts,
        names=['lon_lat'],
        randomness={
            'own_a': features.RandomFieldConfig(n_fields=2),
            'own_b': features.RandomFieldConfig(n_fields=4),
        },
        shared_randomness=['shared'],
    )
    fields = {**component.randomness, **parts.shared_randomness}
    states = features.initial_random_states(fields, cx.field(jax.random.key(0)))
    samples = features.random_samples(fields, states)
    out = component(demo_test_utils.prognostics(), {}, samples)
    for name in ('own_a', 'own_b', 'shared'):
      np.testing.assert_array_equal(
          out[name].data, samples[name].data, err_msg=name
      )
    # Each random field has its own key, so the samples differ.
    self.assertFalse(
        np.array_equal(out['own_a'].data[:2], out['own_b'].data[:2])
    )


class ForcingsTest(absltest.TestCase):

  def test_reads_of_one_dataset_are_merged(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    reads = [
        features.ForcingRead('ocean', {'sst': grid}),
        features.ForcingRead('ocean', {'sst': grid, 'ice': grid}),
    ]
    self.assertEqual(
        set(features.forcing_shapes(reads)['ocean']), {'sst', 'ice'}
    )

  def test_read_on_two_coordinates_raises(self):
    grids = demo_test_utils.grids()
    reads = [
        features.ForcingRead('ocean', {'sst': grids.model.lon_lat_grid}),
        features.ForcingRead('ocean', {'sst': grids.dycore.lon_lat_grid}),
    ]
    with self.assertRaisesRegex(ValueError, "'sst' of 'ocean' is read on"):
      features.forcings_spec(reads)

  def test_forced_feature_with_input_of_forcing_name_raises(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    read = features.ForcingRead('ocean', {'sst': grid})
    feature = features.ForcedInputsFeature(transforms.Identity(), read)
    value = cx.field(np.zeros(grid.shape), grid)
    with self.assertRaisesRegex(ValueError, r"\['sst'\] of 'ocean'"):
      feature({'sst': value}, {'ocean': {'sst': value}}, {})


def _output_shapes(feature: features.Feature, shapes):
  """Shapes of the fields of `feature` for inputs of `shapes`."""
  call = lambda module, *args: module(*args)
  forcing_shapes = features.forcing_shapes(feature.forcing_reads)
  return nnx.eval_shape(call, feature.compute, shapes, forcing_shapes, {})


def _component_features(
    built, parts, *, names, randomness=None, shared_randomness=()
):
  return features.component_features(
      component='Test',
      features=built,
      names=names,
      randomness=randomness or {},
      shared_randomness=shared_randomness,
      parts=parts,
      own_key='prognostics',
      own_inputs=parts.prognostics,
      reads_state=True,
  )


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
