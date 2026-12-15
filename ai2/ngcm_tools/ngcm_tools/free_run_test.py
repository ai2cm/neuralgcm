"""A free run's stop at the first output that is not finite, its summary, and its area means, with a fake model."""

import json
import types

from absl.testing import absltest
import coordax
import fiddle as fdl
import numpy as np
import pandas as pd

from ngcm_tools import demo_config
from ngcm_tools import free_run
from ngcm_tools.scoring import wandb_logging
from terrax.core import coordinates
from terrax.core import spherical_harmonics
import xarray

_LONGITUDES = np.arange(0.0, 360.0, 30.0)
_LATITUDES = np.array([-60.0, -2.0, 2.0, 60.0])
_START = pd.Timestamp('2020-01-30T00')
_PRESSURE = coordinates.PressureLevels.with_era5_levels().centers


class _FakeRunner(free_run.FreeRunner):
  """Gives, at the output `h` hours after the start, every field equal to `seed + h` everywhere, and NaN in t850 from
  `fail_hour` on; records the chunks it was asked for. With `full`, its chunks' full fields are the same values: a
  pressure-level temperature, a 2 m temperature and a modal temperature."""

  def __init__(
      self,
      fail_hour: int | None = None,
      names=tuple(free_run.FIELDS),
      full: bool = False,
      track: bool = False,
  ):
    self.fail_hour = fail_hour
    self._names = names
    self._full = full
    self._track = track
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
    full = {}
    if self._full:
      level = values[:, None]
      full = {
          'temperature': np.repeat(level, len(_PRESSURE), axis=1),
          '2m_temperature': values,
          'modal_temperature': np.broadcast_to(
              (seed + hours)[:, None, None, None], (steps, 2, 4, 3)
          ),
      }
    track = {}
    if self._track:
      level = (seed + hours)[:, None]
      sigma, pressure = 3, len(_PRESSURE)
      track = {
          free_run.StateTrack.POWER: level[..., None] * np.ones((1, sigma, 5)),
          free_run.StateTrack.POWER_HIGH: level * np.ones((1, sigma)),
          free_run.StateTrack.EQUATORIAL_SHARE: np.full(steps, 0.5),
          free_run.StateTrack.MAP: values,
          free_run.StateTrack.T_SIGMA_GLOBAL: level * np.ones((1, sigma)),
          free_run.StateTrack.T_SIGMA_ZONAL: level[..., None] * np.ones(
              (1, sigma, len(_LATITUDES))
          ),
          free_run.StateTrack.T_GLOBAL: level * np.ones((1, pressure)),
          free_run.StateTrack.T_ZONAL: level[..., None] * np.ones(
              (1, pressure, len(_LATITUDES))
          ),
          free_run.StateTrack.T_SIGMA_MAP: values[:, None] * np.ones(
              (1, len(free_run.TRACK_MAP_SIGMA_LEVELS), 1, 1)
          ),
      }
    return state, free_run.Chunk(finite, maps, full, track)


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


class RecentOutputsTest(absltest.TestCase):

  def test_keeps_the_last_outputs_to_the_first_that_is_not_finite(self):
    recent = free_run.RecentOutputs(steps=6)
    outcome = free_run.run_seed(
        _FakeRunner(fail_hour=60, full=True),
        _START,
        seed=0,
        steps=40,
        chunk_steps=4,
        diagnostics=_diagnostics(),
        recent=recent,
    )
    self.assertEqual(outcome.first_non_finite_hour, 60)
    dataset = recent.dataset(_LONGITUDES, _LATITUDES)
    # hours 30..60, across the chunks of 24-48 h and 48-72 h; t850 fails, the full fields stay finite
    hours = (dataset.time.values - np.datetime64(_START)) / np.timedelta64(
        1, 'h'
    )
    np.testing.assert_array_equal(hours, [30, 36, 42, 48, 54, 60])
    self.assertEqual(list(dataset.finite.values), [True] * 5 + [False])
    np.testing.assert_array_equal(
        dataset.temperature.isel(pressure=0, longitude=0, latitude=0), hours
    )
    self.assertEqual(
        dataset.temperature.dims, ('time', 'pressure', 'longitude', 'latitude')
    )
    self.assertEqual(
        dataset['2m_temperature'].dims, ('time', 'longitude', 'latitude')
    )
    self.assertEqual(
        dataset.modal_temperature.dims, ('time', 'sigma', 'm', 'l')
    )
    np.testing.assert_array_equal(dataset.pressure.values, _PRESSURE)

  def test_keeps_fewer_outputs_than_it_was_given_room_for(self):
    recent = free_run.RecentOutputs(steps=100)
    free_run.run_seed(
        _FakeRunner(full=True), _START, 0, 10, 4, _diagnostics(), recent=recent
    )
    self.assertLen(recent, 10)

  def test_needs_full_fields(self):
    with self.assertRaisesRegex(ValueError, 'full_outputs'):
      free_run.run_seed(
          _FakeRunner(),
          _START,
          0,
          4,
          4,
          _diagnostics(),
          recent=free_run.RecentOutputs(4),
      )


class StateTrackTest(absltest.TestCase):

  def test_keeps_every_output_to_the_first_that_is_not_finite(self):
    track = free_run.StateTrack()
    outcome = free_run.run_seed(
        _FakeRunner(fail_hour=60, track=True),
        _START,
        seed=0,
        steps=40,
        chunk_steps=4,
        diagnostics=_diagnostics(),
        track=track,
    )
    self.assertEqual(outcome.first_non_finite_hour, 60)
    dataset = track.dataset(_LONGITUDES, _LATITUDES)
    hours = (dataset.time.values - np.datetime64(_START)) / np.timedelta64(
        1, 'h'
    )
    np.testing.assert_array_equal(hours, np.arange(6, 61, 6))
    self.assertEqual(list(dataset.finite.values), [True] * 9 + [False])
    np.testing.assert_array_equal(
        dataset.divergence_power_high.isel(sigma=0), hours
    )
    self.assertEqual(dataset.divergence_power.dims, ('time', 'sigma', 'l'))
    self.assertEqual(
        dataset.divergence_high_sigma0.dims, ('time', 'longitude', 'latitude')
    )
    self.assertEqual(dataset.equatorial_share_high.dims, ('time',))
    self.assertEqual(
        dataset.temperature_zonal_mean.dims, ('time', 'pressure', 'latitude')
    )
    # the daily maps: the outputs at 00 UTC, hours 24 and 48 from the start at 2020-01-30T00
    days = (dataset.day.values - np.datetime64(_START)) / np.timedelta64(1, 'h')
    np.testing.assert_array_equal(days, [24, 48])
    np.testing.assert_array_equal(
        dataset.temperature_sigma_map.isel(
            longitude=0, latitude=0, map_sigma=0
        ),
        [24, 48],
    )

  def test_keeps_a_run_that_survives(self):
    track = free_run.StateTrack()
    free_run.run_seed(
        _FakeRunner(track=True), _START, 0, 10, 4, _diagnostics(), track=track
    )
    self.assertLen(track.dataset(_LONGITUDES, _LATITUDES).time, 10)

  def test_needs_a_tracking_runner(self):
    with self.assertRaisesRegex(ValueError, 'track_state'):
      free_run.run_seed(
          _FakeRunner(),
          _START,
          0,
          4,
          4,
          _diagnostics(),
          track=free_run.StateTrack(),
      )


class TrackDiagnosticsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.TL63(),
        ylm_grid=coordinates.SphericalHarmonicGrid.TL63(),
    )
    self.latitude = np.asarray(
        self.ylm_map.lon_lat_grid.fields['latitude'].data
    )

  def _divergence(self, total_wavenumber: int) -> np.ndarray:
    """Two sigma levels, each with one coefficient (m = 0) at `total_wavenumber`, 2 at level 0 and 3 at level 1."""
    shape = self.ylm_map.ylm_grid.shape
    divergence = np.zeros((2, *shape), np.float32)
    divergence[0, 0, total_wavenumber] = 2.0
    divergence[1, 0, total_wavenumber] = 3.0
    return divergence

  def _track(self, divergence: np.ndarray, temperature=None):
    if temperature is None:
      temperature = np.zeros_like(divergence)
    observed = np.zeros((3, *self.ylm_map.lon_lat_grid.shape), np.float32)
    return free_run.track_diagnostics(
        divergence, temperature, observed, self.ylm_map, self.latitude
    )

  def test_power_by_level_and_wavenumber_and_its_grid_scale_part(self):
    out = self._track(self._divergence(50))
    power = np.asarray(out[free_run.StateTrack.POWER])
    self.assertEqual(power.shape, (2, self.ylm_map.ylm_grid.shape[1]))
    np.testing.assert_allclose(power[:, 50], [4.0, 9.0])
    self.assertEqual(power.sum(), 13.0)
    np.testing.assert_allclose(out[free_run.StateTrack.POWER_HIGH], [4, 9])
    nodal = np.asarray(out[free_run.StateTrack.MAP])
    self.assertEqual(nodal.shape, self.ylm_map.lon_lat_grid.shape)
    self.assertGreater(np.abs(nodal).max(), 0)
    share = float(out[free_run.StateTrack.EQUATORIAL_SHARE])
    self.assertTrue(0 < share < 1)

  def test_larger_scales_leave_the_grid_scale_part_empty(self):
    out = self._track(self._divergence(41))
    np.testing.assert_array_equal(out[free_run.StateTrack.POWER_HIGH], 0)
    np.testing.assert_array_equal(out[free_run.StateTrack.MAP], 0)

  def test_temperature_means_on_sigma_and_pressure_levels(self):
    grid = self.ylm_map.lon_lat_grid
    sigma_levels = max(free_run.TRACK_MAP_SIGMA_LEVELS) + 1
    # a uniform 250 K on every sigma level, as modal coefficients
    nodal = coordax.field(np.full(grid.shape, 250.0, np.float32), grid)
    constant = np.asarray(
        self.ylm_map.to_modal(nodal)
        .order_as('longitude_wavenumber', 'total_wavenumber')
        .data
    )
    temperature = np.repeat(constant[None], sigma_levels, axis=0)
    # observed: warmer by 1 K per pressure level, and by 10 K north of the equator
    observed = (
        np.arange(3, dtype=np.float32)[:, None, None]
        + 10.0 * (self.latitude > 0)
        + np.zeros((3, *grid.shape), np.float32)
    )
    out = free_run.track_diagnostics(
        np.zeros_like(temperature),
        temperature,
        observed,
        self.ylm_map,
        self.latitude,
    )
    np.testing.assert_allclose(
        out[free_run.StateTrack.T_SIGMA_GLOBAL], 250.0, rtol=1e-4
    )
    self.assertEqual(
        out[free_run.StateTrack.T_SIGMA_ZONAL].shape,
        (sigma_levels, len(self.latitude)),
    )
    self.assertEqual(
        out[free_run.StateTrack.T_SIGMA_MAP].shape,
        (len(free_run.TRACK_MAP_SIGMA_LEVELS), *grid.shape),
    )
    np.testing.assert_allclose(
        out[free_run.StateTrack.T_GLOBAL], [5, 6, 7], rtol=1e-5
    )
    np.testing.assert_allclose(
        out[free_run.StateTrack.T_ZONAL][:, self.latitude > 0],
        np.broadcast_to(10.0 + np.arange(3)[:, None], (3, 32)),
    )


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
  """A flux-diagnostics model's fluxes in the time series, the monthly maps and the daily maps."""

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
    # 2020-01-30: hours 6, 12, 18, 24; 2020-01-31: hours 30, 36, 42 (42 the first not finite, so the run stops there)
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


class TrainingRunnerFluxesTest(absltest.TestCase):

  def test_needs_a_model_with_the_flux_operator(self):
    model = fdl.build(
        demo_config.build_config(
            'unused', *demo_config.split_overrides({'ensemble_shards': 1})
        ).model
    )
    grid = coordinates.LonLatGrid.TL63()
    data = types.SimpleNamespace(
        pressure=xarray.Dataset(
            coords={
                'longitude': grid.fields['longitude'].data,
                'latitude': grid.fields['latitude'].data,
            }
        )
    )
    with self.assertRaisesRegex(ValueError, 'surface_and_toa_fluxes'):
      free_run.training_runner(model, data, xarray.Dataset(), fluxes=True)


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
