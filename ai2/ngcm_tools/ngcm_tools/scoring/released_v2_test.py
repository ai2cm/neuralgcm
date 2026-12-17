"""The released v2 model's initial conditions from ERA5 on a longitude-latitude grid, regridded to TL127 and cached."""

import os
import tempfile

from absl.testing import absltest
import numpy as np
import pandas as pd
import xarray

from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import released_v2

_TIME = pd.Timestamp('2016-01-01T00')
# a 5-degree grid, laid out as ARCO ERA5 is: latitude from north to south, including the poles
_LONGITUDES = np.arange(0.0, 360.0, 5.0)
_LATITUDES = np.arange(90.0, -90.1, -5.0)
_LEVELS = [500, 850, 1000]
# land: every longitude from 0 to 90 E
_LAND = _LONGITUDES <= 90.0
_SST = 290.0


def _era5(times) -> xarray.Dataset:
  """ERA5-like data at `times`: every pressure-level input equal to its level, sea surface temperature `_SST` and
  sea ice cover 0.5 over the ocean, NaN over `_LAND`."""
  times = pd.DatetimeIndex(times)
  shape = (len(times), len(_LEVELS), len(_LATITUDES), len(_LONGITUDES))
  levels = np.array(_LEVELS, float)[None, :, None, None] * np.ones(shape)
  ocean = np.where(_LAND[None, None, :], np.nan, 1.0) * np.ones(
      (len(times), len(_LATITUDES), len(_LONGITUDES))
  )
  pressure_dims = ('time', 'level', 'latitude', 'longitude')
  surface_dims = ('time', 'latitude', 'longitude')
  data = {name: (pressure_dims, levels) for name in released_v2.PRESSURE_INPUTS}
  data[fields.SEA_SURFACE_TEMPERATURE] = (surface_dims, _SST * ocean)
  data[fields.SEA_ICE_COVER] = (surface_dims, 0.5 * ocean)
  return xarray.Dataset(
      data,
      coords={
          'time': times,
          'level': _LEVELS,
          'latitude': _LATITUDES,
          'longitude': _LONGITUDES,
      },
  )


class _Source:
  """Reads `_era5` at a time, recording the times read."""

  def __init__(self):
    self.reads = []

  def __call__(self, time: pd.Timestamp) -> xarray.Dataset:
    self.reads.append(time)
    return _era5([time])


def _fail(time):
  raise AssertionError(f'ERA5 was read at {time}')


class RegridTest(absltest.TestCase):

  def test_regrids_to_tl127_conserving_constants(self):
    regridded = released_v2.regrid_era5(_era5([_TIME]))
    self.assertEqual(regridded.sizes['longitude'], 256)
    self.assertEqual(regridded.sizes['latitude'], 128)
    self.assertEqual(regridded.sizes['timedelta'], 1)
    np.testing.assert_array_equal(regridded.time.values, [np.datetime64(_TIME)])
    temperature = regridded.temperature.transpose(
        'timedelta', 'pressure', 'longitude', 'latitude'
    )
    self.assertEqual(list(temperature.pressure.values), _LEVELS)
    # float32 regridding weights
    np.testing.assert_allclose(
        temperature.values,
        np.array(_LEVELS, float)[None, :, None, None]
        * np.ones(temperature.shape),
        rtol=1e-5,
    )

  def test_ocean_variables_skip_land(self):
    regridded = released_v2.regrid_era5(_era5([_TIME]))
    sst = regridded[fields.SEA_SURFACE_TEMPERATURE].isel(timedelta=0)
    sst = sst.transpose('longitude', 'latitude')
    longitudes = sst.longitude.values
    # TL127 cells wholly within the land (well inside 0-90 E) are NaN; those wholly outside are the ocean's value
    np.testing.assert_array_equal(
        np.isnan(sst.values[(longitudes > 2) & (longitudes < 88)]), True
    )
    ocean = sst.values[(longitudes > 95) & (longitudes < 355)]
    np.testing.assert_allclose(ocean, _SST, rtol=1e-5)
    # a coastal cell, part land, takes the ocean's value from its ocean part
    np.testing.assert_allclose(
        np.nanmax(np.abs(sst.values - _SST)), 0.0, atol=1e-3
    )

  def test_ocean_mask_is_where_sst_is_finite(self):
    regridded = released_v2.regrid_era5(_era5([_TIME]))
    mask = released_v2.ocean_mask(regridded)
    self.assertEqual(mask.shape, (256, 128))
    sst = (
        regridded[fields.SEA_SURFACE_TEMPERATURE]
        .isel(timedelta=0)
        .transpose('longitude', 'latitude')
    )
    np.testing.assert_array_equal(mask, np.isfinite(sst.values))
    self.assertTrue(0 < mask.mean() < 1)


class InitialConditionsTest(absltest.TestCase):

  def test_caches_each_time_and_reads_it_back(self):
    with tempfile.TemporaryDirectory() as directory:
      source = _Source()
      built = released_v2.InitialConditions(directory, source)(_TIME)
      self.assertEqual(os.listdir(directory), ['20160101T00.nc'])
      cached = released_v2.InitialConditions(directory, _fail)(_TIME)
    xarray.testing.assert_identical(built, cached)
    self.assertEqual(source.reads, [_TIME])

  def test_reads_a_time_once_for_each_of_its_members(self):
    source = _Source()
    initial_conditions = released_v2.InitialConditions(None, source)
    first = initial_conditions(_TIME)
    second = initial_conditions(_TIME)
    self.assertIs(first, second)
    self.assertEqual(source.reads, [_TIME])

  def test_prefetched_times_are_read_once_in_order(self):
    source = _Source()
    times = [_TIME + pd.Timedelta(hours=hours) for hours in (0, 6, 12)]
    initial_conditions = released_v2.InitialConditions(None, source)
    initial_conditions.prefetch(times)
    for time in times:
      initial = initial_conditions(time)
      np.testing.assert_array_equal(initial.time.values, [np.datetime64(time)])
    self.assertEqual(source.reads, times)


class ObservationQueriesTest(absltest.TestCase):

  def test_observes_the_atmosphere_as_our_checkpoints_and_the_ocean_on_tl127(
      self,
  ):
    queries = released_v2.observation_queries(ocean=True)
    ocean = queries.pop(released_v2.OCEAN_OPERATOR)
    self.assertEqual(queries, forecasts.observation_queries())
    self.assertEqual(
        ocean,
        {name: released_v2.model_grid() for name in fields.OCEAN_VARIABLES},
    )
    self.assertNotIn(
        released_v2.OCEAN_OPERATOR, released_v2.observation_queries()
    )


if __name__ == '__main__':
  absltest.main()
