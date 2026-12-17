"""Free runs of Google's released v2 coupled model (`free_run.CoupledV2Runner`), with a fake model observed as it is."""

import dataclasses

from absl.testing import absltest
import coordax as cx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from terrax.core import coordinates
import xarray

from ngcm_tools import free_run
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import released_v2

_START = pd.Timestamp('2016-01-01T00')
_SST = 280.0
# the fake model's ocean (on TL127) and ERA5's (on TL63): east of 90 E and of 60 E. The model's initial conditions have
# ocean east of 45 E: as the real model's, its own land-sea mask leaves it fewer ocean points than its inputs have.
_MODEL_OCEAN_EAST_OF = 90.0
_ERA5_OCEAN_EAST_OF = 60.0
_INPUT_OCEAN_EAST_OF = 45.0


def _longitudes(grid: coordinates.LonLatGrid) -> np.ndarray:
  return np.asarray(grid.fields['longitude'].data)


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class _FakeModel:
  """Stands in for the v2 model's `api.InferenceModel`: its state is the hours run; every atmosphere field it is
  observed in equals them, and its sea surface temperature is `_SST` plus them over its ocean and NaN elsewhere, as
  is its sea ice cover; from `nan_at_hour` on, the sea surface temperature is NaN at `nan_longitude` too.
  """

  nan_at_hour: int | None = None
  nan_longitude: float = 180.0

  timestep = np.timedelta64(1, 'h')
  inputs_spec = {}

  def assimilate(self, inputs, dynamic_inputs, rng):
    del inputs, dynamic_inputs, rng
    return jnp.zeros(())

  def advance(self, state, dynamic_inputs):
    del dynamic_inputs
    return state + 1

  def observe(self, state, queries, dynamic_inputs):
    del dynamic_inputs
    observation = {}
    for key, query in queries.items():
      observation[key] = {}
      for name, coordinate in query.items():
        shape = coordinate.shape
        if key == released_v2.OCEAN_OPERATOR:
          longitudes = _longitudes(coordinate)
          sst = jnp.where(
              longitudes[:, None] > _MODEL_OCEAN_EAST_OF, _SST + state, jnp.nan
          ) * jnp.ones(shape)
          if self.nan_at_hour is not None:
            sst = jnp.where(
                (longitudes[:, None] == self.nan_longitude)
                & (state >= self.nan_at_hour),
                jnp.nan,
                sst,
            )
          values = sst if name == fields.SEA_SURFACE_TEMPERATURE else sst * 0
        else:
          values = jnp.full(shape, state)
        observation[key][name] = cx.field(values, coordinate)
    return observation


def _initial_conditions(time: pd.Timestamp) -> xarray.Dataset:
  """The v2 model's initial conditions as `released_v2.InitialConditions` gives them, ocean east of
  `_INPUT_OCEAN_EAST_OF`."""
  grid = released_v2.model_grid()
  longitudes = _longitudes(grid)
  latitudes = np.asarray(grid.fields['latitude'].data)
  ocean = np.where(longitudes[:, None] > _INPUT_OCEAN_EAST_OF, _SST, np.nan)
  ocean = ocean * np.ones((len(longitudes), len(latitudes)))
  surface_dims = ('timedelta', 'longitude', 'latitude')
  pressure_dims = ('timedelta', 'pressure', 'longitude', 'latitude')
  data = {
      name: (pressure_dims, np.ones((1, 1, len(longitudes), len(latitudes))))
      for name in released_v2.PRESSURE_INPUTS
  }
  for name in released_v2.OCEAN_INPUTS:
    data[name] = (surface_dims, ocean[None])
  data['time'] = ('timedelta', [np.datetime64(time)])
  return xarray.Dataset(
      data,
      coords={
          'timedelta': [np.timedelta64(0, 'h')],
          'pressure': [850.0],
          'longitude': longitudes,
          'latitude': latitudes,
      },
  )


def _runner(model: _FakeModel) -> free_run.CoupledV2Runner:
  tl63 = coordinates.LonLatGrid.TL63()
  era5_ocean = _longitudes(tl63)[:, None] > _ERA5_OCEAN_EAST_OF
  era5_ocean = era5_ocean * np.ones(tl63.shape, bool)
  return free_run.CoupledV2Runner(model, _initial_conditions, era5_ocean)


class CoupledV2RunnerTest(absltest.TestCase):

  def test_observes_the_atmosphere_and_the_ocean_on_tl63_every_6_hours(self):
    runner = _runner(_FakeModel())
    state = runner.initialize(_START, seed=0)
    state, chunk = runner.advance(state, _START, 2)
    self.assertEqual(set(chunk.maps), set(free_run.FIELDS))
    self.assertEqual(list(chunk.finite), [True, True])
    np.testing.assert_array_equal(chunk.maps['t850'][:, 0, 0], [6, 12])
    sst = chunk.maps['sst']
    self.assertEqual(sst.shape, (2, 128, 64))
    longitudes = _longitudes(coordinates.LonLatGrid.TL63())
    ocean = runner.ocean(_START)
    # kept on the points of ERA5's ocean that hold some of the model's, with the model's value there, conserved by
    # the regridding
    np.testing.assert_array_equal(
        np.isfinite(sst), np.broadcast_to(ocean, sst.shape)
    )
    np.testing.assert_allclose(
        sst[:, ocean],
        (_SST + np.array([[6.0], [12.0]])) * np.ones_like(sst[:, ocean]),
        rtol=1e-6,
    )
    # the next chunk carries on from the state
    _, chunk = runner.advance(state, _START + pd.Timedelta(hours=12), 1)
    np.testing.assert_array_equal(chunk.maps['t850'][:, 0, 0], [18])

  def test_its_ocean_is_kept_where_era5_and_the_model_both_have_ocean(self):
    runner = _runner(_FakeModel())
    tl127 = _longitudes(released_v2.model_grid())
    np.testing.assert_array_equal(
        runner.model_ocean(_START)[:, 0], tl127 > _MODEL_OCEAN_EAST_OF
    )
    tl63 = _longitudes(coordinates.LonLatGrid.TL63())
    ocean = runner.ocean(_START)[:, 0]
    # TL63 cells (1.4 degrees wide) wholly east of the model's coast, and none wholly west of it
    self.assertTrue(ocean[tl63 > _MODEL_OCEAN_EAST_OF + 2].all())
    self.assertFalse(ocean[tl63 < _MODEL_OCEAN_EAST_OF - 2].any())

  def test_an_output_is_not_finite_if_its_ocean_is_not_on_the_models_ocean(
      self,
  ):
    longitudes = _longitudes(released_v2.model_grid())
    on_ocean = float(longitudes[longitudes > _MODEL_OCEAN_EAST_OF][10])
    runner = _runner(_FakeModel(nan_at_hour=12, nan_longitude=on_ocean))
    _, chunk = runner.advance(runner.initialize(_START, 0), _START, 3)
    self.assertEqual(list(chunk.finite), [True, False, False])

  def test_its_land_nans_are_not_a_failure(self):
    longitudes = _longitudes(released_v2.model_grid())
    on_land = float(longitudes[longitudes <= _MODEL_OCEAN_EAST_OF][10])
    runner = _runner(_FakeModel(nan_at_hour=0, nan_longitude=on_land))
    _, chunk = runner.advance(runner.initialize(_START, 0), _START, 2)
    self.assertEqual(list(chunk.finite), [True, True])

  def test_a_run_with_its_ocean_series(self):
    runner = _runner(_FakeModel())
    tl63 = coordinates.LonLatGrid.TL63()
    diagnostics = free_run.Diagnostics(
        _longitudes(tl63),
        np.asarray(tl63.fields['latitude'].data),
        runner.names,
    )
    outcome = free_run.run_seed(runner, _START, 0, 4, 2, diagnostics)
    self.assertEqual(outcome, free_run.SeedOutcome(0, 24, None))
    series = diagnostics.series()
    np.testing.assert_allclose(
        series.sst.values, _SST + 6.0 * np.arange(1, 5), rtol=1e-6
    )
    np.testing.assert_array_equal(series.sea_ice_area_nh.values, 0.0)


if __name__ == '__main__':
  absltest.main()
