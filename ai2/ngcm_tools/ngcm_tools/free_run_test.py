"""A free run's stop at the first output that is not finite, its summary, and its area means, with a fake model."""

import json
import types

from absl.testing import absltest
import numpy as np
import pandas as pd
import xarray

from ngcm_tools import free_run
from ngcm_tools.scoring import wandb_logging

_LONGITUDES = np.arange(0.0, 360.0, 30.0)
_LATITUDES = np.array([-60.0, -2.0, 2.0, 60.0])
_START = pd.Timestamp('2020-01-30T00')


class _FakeRunner(free_run.FreeRunner):
  """Gives, at the output `h` hours after the start, every field equal to `seed + h` everywhere, and NaN in t850 from
  `fail_hour` on; records the chunks it was asked for."""

  def __init__(
      self, fail_hour: int | None = None, names=tuple(free_run.FIELDS)
  ):
    self.fail_hour = fail_hour
    self._names = names
    self.chunks = []

  @property
  def names(self) -> tuple[str, ...]:
    return self._names

  def initialize(
      self, start: pd.Timestamp, seed: int
  ) -> tuple[pd.Timestamp, int]:
    return start, seed

  def advance(self, state, chunk_start, steps):
    start, seed = state
    self.chunks.append((chunk_start, steps))
    hours = np.array([
        (time - start) / pd.Timedelta(hours=1)
        for time in free_run.output_times(chunk_start, steps)
    ])
    values = (seed + hours)[:, None, None] * np.ones(
        (steps, len(_LONGITUDES), len(_LATITUDES))
    )
    maps = {name: values.copy() for name in self.names}
    if self.fail_hour is not None:
      maps['t850'][hours >= self.fail_hour] = np.nan
    finite = np.all(
        [np.isfinite(values).all(axis=(1, 2)) for values in maps.values()],
        axis=0,
    )
    return state, free_run.Chunk(finite, maps)


def _diagnostics(names=tuple(free_run.FIELDS)) -> free_run.Diagnostics:
  return free_run.Diagnostics(_LONGITUDES, _LATITUDES, names)


class RunSeedTest(absltest.TestCase):

  def test_runs_every_step_in_chunks_carrying_on_from_each_chunks_end(self):
    runner, diagnostics = _FakeRunner(), _diagnostics()
    outcome = free_run.run_seed(
        runner, _START, seed=3, steps=10, chunk_steps=4, diagnostics=diagnostics
    )
    self.assertEqual(outcome, free_run.SeedOutcome(3, 60, None))
    self.assertEqual(outcome.days_finite, 2.5)
    self.assertEqual(
        runner.chunks,
        [
            (_START, 4),
            (_START + pd.Timedelta(hours=24), 4),
            (_START + pd.Timedelta(hours=48), 2),
        ],
    )
    series = diagnostics.series()
    np.testing.assert_array_equal(
        series.time.values,
        pd.date_range(_START + pd.Timedelta(hours=6), periods=10, freq='6h'),
    )
    np.testing.assert_allclose(series.t850.values, 3 + 6 * np.arange(1, 11))
    self.assertTrue(series.finite.values.all())

  def test_stops_at_the_first_output_that_is_not_finite(self):
    runner, diagnostics = _FakeRunner(fail_hour=30), _diagnostics()
    outcome = free_run.run_seed(
        runner, _START, seed=0, steps=40, chunk_steps=4, diagnostics=diagnostics
    )
    self.assertEqual(outcome, free_run.SeedOutcome(0, 30, 30))
    self.assertEqual(outcome.days_finite, 1.0)
    # the chunk holding hour 30 (24-48 h) is the last run
    self.assertLen(runner.chunks, 2)
    series = diagnostics.series()
    self.assertEqual(list(series.finite.values), [True] * 4 + [False])
    self.assertTrue(np.isnan(series.t850.values[-1]))
    self.assertEqual(series.z500.values[-1], 30)

  def test_a_failure_at_the_first_output(self):
    outcome = free_run.run_seed(
        _FakeRunner(fail_hour=0), _START, 0, 8, 8, _diagnostics()
    )
    self.assertEqual(outcome, free_run.SeedOutcome(0, 6, 6))
    self.assertEqual(outcome.days_finite, 0.0)

  def test_reports_each_chunks_size(self):
    sizes = []
    free_run.run_seed(
        _FakeRunner(),
        _START,
        0,
        5,
        2,
        _diagnostics(),
        on_chunk=lambda count, seconds: sizes.append(count),
    )
    self.assertEqual(sizes, [2, 2, 1])


class MonthlyMapsTest(absltest.TestCase):

  def test_average_each_months_finite_outputs(self):
    diagnostics = _diagnostics()
    # outputs every 6 h from 2020-01-30T06; February starts at hour 48
    free_run.run_seed(_FakeRunner(fail_hour=60), _START, 0, 20, 20, diagnostics)
    maps = diagnostics.monthly_maps()
    np.testing.assert_array_equal(
        maps.month.values,
        np.array(['2020-01-01', '2020-02-01'], 'datetime64[ns]'),
    )
    # January: hours 6..42 (7 outputs); February: hours 48, 54 (60 is not finite and left out)
    self.assertEqual(list(maps.n_outputs.values), [7, 2])
    np.testing.assert_allclose(maps.z500.values[0], 24.0)
    np.testing.assert_allclose(maps.t850.values[1], 51.0)
    self.assertEqual(
        set(maps.data_vars), set(free_run.MAP_FIELDS) | {'n_outputs'}
    )

  def test_leave_out_fields_the_model_lacks(self):
    names = ('t850', 'z500', 'u850', 'tp6h')
    diagnostics = _diagnostics(names)
    free_run.run_seed(_FakeRunner(names=names), _START, 0, 4, 4, diagnostics)
    self.assertNotIn('t2m', diagnostics.series())
    self.assertIn('t850', diagnostics.series())


class FluxDiagnosticsTest(absltest.TestCase):
  """A run's fluxes in the time series, the monthly maps and the daily maps."""

  _NAMES = tuple(free_run.FIELDS) + free_run.FLUX_FIELDS

  def test_series_and_monthly_maps_hold_the_fluxes_with_units_and_sign(self):
    diagnostics = _diagnostics(self._NAMES)
    free_run.run_seed(
        _FakeRunner(names=self._NAMES), _START, 0, 8, 8, diagnostics
    )
    series = diagnostics.series()
    maps = diagnostics.monthly_maps()
    for name in free_run.FLUX_FIELDS:
      np.testing.assert_allclose(series[name].values, 6.0 * np.arange(1, 9))
      for dataset in (series, maps):
        self.assertEqual(dataset[name].attrs['units'], 'W m-2')
      self.assertEqual(
          maps[name].attrs['sign_convention'],
          'positive downward'
          if name in ('DSWRFsfc', 'DLWRFsfc')
          else 'positive upward',
      )
    # January: hours 6..42
    np.testing.assert_allclose(maps.LHTFLsfc.values[0], 24.0)
    self.assertEqual(
        set(maps.data_vars),
        set(free_run.MAP_FIELDS) | set(free_run.FLUX_FIELDS) | {'n_outputs'},
    )

  def test_daily_maps_cover_each_day_from_06_to_the_next_00_utc(self):
    diagnostics = free_run.Diagnostics(
        _LONGITUDES, _LATITUDES, self._NAMES, free_run.FLUX_FIELDS
    )
    # outputs at hours 6..48 from 2020-01-30T00; hour 42 is not finite
    free_run.run_seed(
        _FakeRunner(names=self._NAMES, fail_hour=42),
        _START,
        0,
        8,
        8,
        diagnostics,
    )
    daily = diagnostics.daily_maps()
    np.testing.assert_array_equal(
        daily.day.values,
        np.array(['2020-01-30', '2020-01-31'], 'datetime64[ns]'),
    )
    # 2020-01-30: hours 6, 12, 18, 24; 2020-01-31: hours 30, 36 (42, the first not finite, ends the run unaveraged)
    self.assertEqual(list(daily.n_outputs.values), [4, 2])
    np.testing.assert_allclose(daily.DSWRFsfc.values[0], 15.0)
    np.testing.assert_allclose(daily.DSWRFsfc.values[1], 33.0)
    self.assertEqual(
        set(daily.data_vars), set(free_run.FLUX_FIELDS) | {'n_outputs'}
    )

  def test_daily_maps_only_of_fields_the_run_has(self):
    with self.assertRaisesRegex(ValueError, 'does not have'):
      free_run.Diagnostics(
          _LONGITUDES, _LATITUDES, tuple(free_run.FIELDS), ('DSWRFsfc',)
      )

  def test_era5_chunk_reads_the_fluxes_at_the_outputs(self):
    times = free_run.output_times(_START, 3)
    store_times = pd.date_range(_START, periods=6, freq='6h')
    shape = (len(store_times), len(_LONGITUDES), len(_LATITUDES))
    hours = np.arange(len(store_times), dtype=float)[:, None, None] * 6

    def dataset(variables, extra_dims=()):
      return xarray.Dataset(
          {
              name: (('time', *extra_dims, 'longitude', 'latitude'), values)
              for name, values in variables.items()
          },
          coords={
              'time': store_times,
              'longitude': _LONGITUDES,
              'latitude': _LATITUDES,
          },
      )

    pressure = dataset(
        {
            name: hours[:, None] + np.zeros(
                (1, 2, len(_LONGITUDES), len(_LATITUDES))
            )
            for name in ('temperature', 'geopotential', 'u_component_of_wind')
        },
        ('level',),
    ).assign_coords(level=[500, 850])
    data = types.SimpleNamespace(
        pressure=pressure,
        surface=dataset({'2m_temperature': hours + np.zeros(shape)}),
        precipitation=dataset(
            {'total_precipitation_6hr': hours + np.zeros(shape)}
        ),
    )
    fluxes = dataset({
        name: hours + index + np.zeros(shape)
        for index, name in enumerate(free_run.FLUX_FIELDS)
    })
    chunk = free_run.era5_chunk(data, times, fluxes)
    for index, name in enumerate(free_run.FLUX_FIELDS):
      np.testing.assert_allclose(
          chunk.maps[name][:, 0, 0], [6 + index, 12 + index, 18 + index]
      )
    self.assertNotIn('DSWRFsfc', free_run.era5_chunk(data, times).maps)


# ERA5 fluxes, positive downward, by their names in the flux store, and the ACE2-ERA5 fluxes they make, worked out by
# hand: surface SW down 200 of which 30 reflected; LW down 340, up 400; TOA SW in 340, out 100; OLR 240; latent and
# sensible heat 80 and 15 W m-2 from the surface to the atmosphere
_ERA5_FLUXES = {
    'surface_solar_radiation_downwards': 200.0,
    'surface_net_solar_radiation': 170.0,
    'surface_thermal_radiation_downwards': 340.0,
    'surface_net_thermal_radiation': -60.0,
    'toa_incident_solar_radiation': 340.0,
    'top_net_solar_radiation': 240.0,
    'top_net_thermal_radiation': -240.0,
    'surface_latent_heat_flux': -80.0,
    'surface_sensible_heat_flux': -15.0,
}
_ACE_FLUXES = {
    'DSWRFsfc': 200.0,
    'DLWRFsfc': 340.0,
    'USWRFsfc': 30.0,
    'ULWRFsfc': 400.0,
    'USWRFtoa': 100.0,
    'ULWRFtoa': 240.0,
    'LHTFLsfc': 80.0,
    'SHTFLsfc': 15.0,
}


class AceFluxesTest(absltest.TestCase):

  def test_converts_era5_fluxes_to_ace_names_and_signs(self):
    fluxes = free_run.ace_fluxes(
        {name: np.full((2, 3), value) for name, value in _ERA5_FLUXES.items()}
    )
    self.assertEqual(set(fluxes), set(free_run.FLUX_FIELDS))
    for name, value in _ACE_FLUXES.items():
      np.testing.assert_allclose(fluxes[name], value, err_msg=name)

  def test_era5_fluxes_from_the_store_in_float32_with_their_attributes(self):
    times = pd.date_range(_START, periods=2, freq='6h')
    shape = (len(times), len(_LONGITUDES), len(_LATITUDES))
    store = xarray.Dataset(
        {
            name: (
                ('time', 'longitude', 'latitude'),
                np.full(shape, value, np.float32),
            )
            for name, value in _ERA5_FLUXES.items()
        },
        coords={
            'time': times,
            'longitude': _LONGITUDES,
            'latitude': _LATITUDES,
        },
    ).chunk()
    fluxes = free_run.era5_fluxes(store)
    for name, value in _ACE_FLUXES.items():
      self.assertEqual(fluxes[name].dtype, np.float32)
      np.testing.assert_allclose(fluxes[name].values, value, err_msg=name)
      self.assertEqual(fluxes[name].attrs['units'], 'W m-2')
    self.assertEqual(
        fluxes.LHTFLsfc.attrs['sign_convention'], 'positive upward'
    )


class AreaMeanTest(absltest.TestCase):

  def test_weights_by_cos_latitude(self):
    values = np.ones((len(_LONGITUDES), len(_LATITUDES))) * _LATITUDES
    values = np.abs(values)
    weights = np.cos(np.deg2rad(_LATITUDES))
    expected = (np.abs(_LATITUDES) * weights).sum() / weights.sum()
    self.assertAlmostEqual(
        float(free_run.area_mean(values[None], _LATITUDES)[0]), expected
    )

  def test_trade_wind_box_is_5s_5n_160_250e(self):
    diagnostics = _diagnostics()
    u850 = np.zeros((1, len(_LONGITUDES), len(_LATITUDES)))
    in_longitudes = (_LONGITUDES >= 160) & (_LONGITUDES <= 250)
    in_latitudes = np.abs(_LATITUDES) <= 5
    u850[0][np.ix_(in_longitudes, in_latitudes)] = -7.0
    # outside the box, the wind is anything
    u850[0][:, ~in_latitudes] = 100.0
    u850[0][~in_longitudes, :] = 100.0
    maps = {name: np.zeros_like(u850) for name in free_run.FIELDS}
    maps['u850'] = u850
    times = free_run.output_times(_START, 1)
    diagnostics.add(times, free_run.Chunk(np.array([True]), maps))
    self.assertEqual(
        float(diagnostics.series()[free_run.TRADE_WIND_SERIES].values[0]), -7.0
    )


class SummaryTest(absltest.TestCase):

  def test_gives_each_seeds_hours_and_first_non_finite_hour(self):
    outcomes = [
        free_run.SeedOutcome(0, 8784, None),
        free_run.SeedOutcome(1, 1704, 1704),
    ]
    summary = free_run.summary({'days': 366}, outcomes)
    # as written to summary.json
    summary = json.loads(json.dumps(summary))
    self.assertEqual(
        summary['seeds'],
        {
            '0': {
                'hours_run': 8784,
                'first_non_finite_hour': None,
                'days_finite': 366.0,
            },
            '1': {
                'hours_run': 1704,
                'first_non_finite_hour': 1704,
                'days_finite': 70.75,
            },
        },
    )
    self.assertEqual(summary['min_days_finite'], 70.75)
    self.assertEqual(summary['config'], {'days': 366})


class WandbRowsTest(absltest.TestCase):

  def test_one_row_per_output_with_every_series(self):
    seed, era5 = _diagnostics(), _diagnostics()
    free_run.run_seed(_FakeRunner(fail_hour=12), _START, 0, 4, 4, seed)
    free_run.run_seed(_FakeRunner(), _START, 0, 4, 4, era5)
    rows = free_run.wandb_rows({'seed0': seed.series(), 'era5': era5.series()})
    self.assertLen(rows, 4)
    self.assertEqual(rows[0][wandb_logging.STEP_KEY], 1)
    self.assertEqual(rows[0][wandb_logging.LEAD_KEY], 6)
    self.assertEqual(rows[0]['inference/seed0/weighted_mean/z500'], 6.0)
    self.assertEqual(rows[1]['inference/seed0/finite'], 0)
    self.assertNotIn('inference/seed0/finite', rows[2])
    self.assertEqual(
        rows[3]['inference/era5/weighted_mean/u850_trade_wind_box'], 24.0
    )


if __name__ == '__main__':
  absltest.main()
