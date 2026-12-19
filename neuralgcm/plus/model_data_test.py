"""Tests for values derived from data."""

import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
import numpy as np
from neuralgcm.plus import model_data
from neuralgcm.plus import test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from terrax.core import coordinates
import xarray

_SCALARS = {'temperature': 0.5, 'u_component_of_wind': 8.0}
_PROFILES = {'specific_humidity': ((0.1, 0.5, 0.9), (1e-7, 1e-5, 5e-4))}


def _fields_equal(actual, expected):
  return set(actual) == set(expected) and all(
      np.array_equal(actual[k].data, expected[k].data)
      and actual[k].coordinate == expected[k].coordinate
      for k in expected
  )


class ModelDataTest(parameterized.TestCase):

  def test_from_datasets_keeps_used_variables(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    surface = test_utils.orography_dataset(grid)
    surface['land_sea_mask'] = test_utils.land_sea_mask(grid)
    surface['unused'] = surface['orography'] * 2
    data = model_data.ModelData.from_datasets(surface, {})
    self.assertEqual(
        sorted(map(str, data.surface.data_vars)), ['land_sea_mask', 'orography']
    )

  def test_geopotential_is_used_without_orography(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    surface = test_utils.orography_dataset(grid)
    surface = surface.rename(orography='geopotential_at_surface')
    data = model_data.ModelData.from_datasets(surface, {})
    self.assertEqual(list(data.surface.data_vars), ['geopotential_at_surface'])

  def test_missing_orography_raises(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    surface = test_utils.land_sea_mask(grid).to_dataset(name='land_sea_mask')
    with self.assertRaisesRegex(ValueError, 'needs one of'):
      model_data.ModelData.from_datasets(surface, {})

  def test_missing_land_sea_mask_raises_when_read(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    data = model_data.ModelData.from_datasets(
        test_utils.orography_dataset(grid), {}
    )
    with self.assertRaisesRegex(ValueError, "no 'land_sea_mask'"):
      data.land_sea_mask()

  def test_check_grid_raises_on_other_grid(self):
    grids = test_utils.small_grids(separate_dycore=True)
    data = test_utils.model_data(grids.dycore.lon_lat_grid)
    data.check_grid(grids.dycore.lon_lat_grid)
    with self.assertRaisesRegex(ValueError, 'does not match the model grid'):
      data.check_grid(grids.model.lon_lat_grid)

  def test_latitude_first_surface_data_is_accepted(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    surface = test_utils.model_data(grid).surface
    data = model_data.ModelData.from_datasets(
        surface.transpose('latitude', 'longitude'), {}
    )
    data.check_grid(grid)
    xarray.testing.assert_identical(data.surface, surface)

  def test_unknown_scale_table_raises(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    data = test_utils.model_data(grid)
    with self.assertRaisesRegex(ValueError, 'not in the model data'):
      data.scale_table('physics_tendency')

  def test_multidimensional_scale_raises(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    table = xarray.Dataset({'t': (('a', 'b'), np.ones((2, 2)))})
    with self.assertRaisesRegex(ValueError, 'scalars or vertical profiles'):
      test_utils.model_data(grid, scales={'bad': table})

  def test_config_loads_files(self):
    grid = test_utils.small_grids(False).model.lon_lat_grid
    surface = test_utils.orography_dataset(grid)
    surface['land_sea_mask'] = test_utils.land_sea_mask(grid)
    table = model_data.scale_table(_SCALARS, _PROFILES, dim='sigma')
    with tempfile.TemporaryDirectory() as tmp:
      surface_path = os.path.join(tmp, 'surface.nc')
      table_path = os.path.join(tmp, 'scales.nc')
      surface.to_netcdf(surface_path)
      table.to_netcdf(table_path)
      loaded = model_data.ModelDataConfig(
          surface_path=surface_path, scales={'tendency': table_path}
      ).load()
    xarray.testing.assert_identical(loaded.surface, surface)
    xarray.testing.assert_identical(loaded.scale_table('tendency'), table)


class StandardizeFromNormalizedTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('sigma', coordinates.SigmaLevels.equidistant(8), 'sigma'),
      (
          'pressure',
          coordinates.PressureLevels([100.0, 300.0, 500.0, 850.0, 1000.0]),
          'pressure',
      ),
  )
  def test_matches_reference(self, levels, dim):
    if dim == 'pressure':
      profiles = {
          'specific_humidity': ((30.0, 500.0, 1000.0), (1e-7, 1e-5, 5e-4))
      }
    else:
      profiles = _PROFILES
    variables = (*_SCALARS, *profiles)
    table = model_data.scale_table(_SCALARS, profiles, dim=dim)
    actual = model_data.standardize_from_normalized(table, variables, levels)
    # The demo builds its standardizer by hand from the same tables, so it
    # is an independent implementation to compare against.
    expected = demo._build_zero_mean_standardizer(
        variables, _SCALARS, profiles, levels
    )
    self.assertTrue(_fields_equal(actual.shifts, expected.shifts))
    self.assertTrue(_fields_equal(actual.scales, expected.scales))
    self.assertEqual(actual.from_normalized, expected.from_normalized)

  def test_shifts(self):
    levels = coordinates.SigmaLevels.equidistant(4)
    table = model_data.scale_table({'t2m': 15.0}, {}, dim='sigma')
    shifts = model_data.scale_table({'t2m': 287.0}, {}, dim='sigma')
    actual = model_data.standardize_from_normalized(
        table, ['t2m'], levels, shifts=shifts
    )
    result = actual({'t2m': cx.field(np.array(1.0))})
    np.testing.assert_allclose(np.asarray(result['t2m'].data), 302.0)

  def test_profiled_shifts_are_interpolated_linearly(self):
    levels = coordinates.SigmaLevels.equidistant(4)
    ticks, means = (0.1, 0.9), (-2.0, 6.0)
    table = model_data.scale_table({'t': 1.0}, {}, dim='sigma')
    shifts = model_data.scale_table({}, {'t': (ticks, means)}, dim='sigma')
    actual = model_data.standardize_from_normalized(
        table, ['t'], levels, shifts=shifts
    )
    result = actual({'t': cx.field(np.zeros(4), levels)})
    expected = np.interp(levels.centers, ticks, means)
    actual_t = np.asarray(result['t'].data)
    np.testing.assert_allclose(actual_t, expected, rtol=1e-6)
    self.assertLess(actual_t.min(), 0)

  def test_profile_on_other_kind_of_levels_raises(self):
    table = model_data.scale_table({}, _PROFILES, dim='sigma')
    levels = coordinates.PressureLevels([100.0, 500.0, 1000.0])
    with self.assertRaisesRegex(ValueError, 'pressure_ dimension'):
      model_data.standardize_from_normalized(
          table, ['specific_humidity'], levels
      )

  def test_decreasing_reference_levels_raise(self):
    profiles = {'specific_humidity': ((0.9, 0.5, 0.1), (5e-4, 1e-5, 1e-7))}
    table = model_data.scale_table({}, profiles, dim='sigma')
    with self.assertRaisesRegex(ValueError, 'must be increasing'):
      model_data.standardize_from_normalized(
          table, ['specific_humidity'], coordinates.SigmaLevels.equidistant(4)
      )

  def test_missing_variable_raises(self):
    table = model_data.scale_table(_SCALARS, {}, dim='sigma')
    with self.assertRaisesRegex(ValueError, 'no scales for'):
      model_data.standardize_from_normalized(
          table, ['geopotential'], coordinates.SigmaLevels.equidistant(4)
      )


if __name__ == '__main__':
  absltest.main()
