"""Tests of the statistics of free runs, on synthetic fields with known values."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
from neuralgcm.plus import free_run
import numpy as np
import xarray

_LONGITUDE = np.arange(0.0, 360.0, 5.0)
# Latitudes 2.5 and -2.5 are in the trade-wind box, 7.5 and -7.5 are not.
_LATITUDE = np.arange(-87.5, 90.0, 5.0)
_FIELDS = {
    't850': free_run.MapField('era5:pressure', 'temperature', 850.0),
    'z500': free_run.MapField('era5:pressure', 'geopotential', 500.0),
    'u850': free_run.MapField('era5:pressure', 'u_component_of_wind', 850.0),
}
_LEVELS = np.array([500.0, 850.0])
_STATISTICS = free_run.Statistics(
    fields=_FIELDS,
    drift=('t850',),
    time_mean_rmse=('z500', 't850', 'u850'),
    trade_wind='u850',
    longitude=_LONGITUDE,
    latitude=_LATITUDE,
)
# Daily outputs over 2020, a leap year: 90, 91, 92 and 92 outputs in its
# quarters, and the last output, 2021-01-01, in none.
_SCHEDULE = free_run.Schedule(
    start=np.datetime64('2020-01-01T00', 's'),
    interval=np.timedelta64(1, 'D'),
    outputs=366,
    chunk_outputs=30,
)
_MEMBERS = 3
# Member 2 is not finite from its output 200, in the third quarter.
_FIRST_NON_FINITE = 200
_IN_BOX = (
    (_LONGITUDE >= 160) & (_LONGITUDE <= 250),
    np.abs(_LATITUDE) <= 5,
)
_TROPICS = (np.abs(_LATITUDE) < 30).astype(float)


def _era5() -> dict[str, np.ndarray]:
  """ERA5's maps at the outputs, of shape (time, longitude, latitude)."""
  shape = (_SCHEDULE.outputs, len(_LONGITUDE), len(_LATITUDE))
  days = np.arange(_SCHEDULE.outputs)[:, None, None]
  u850 = np.full(shape, 3.0)
  box = np.zeros(shape[1:], bool)
  box[np.ix_(*_IN_BOX)] = True
  u850[:, box] = -6.0
  return {
      't850': 250.0 + 0.01 * days + np.zeros(shape),
      'z500': 5.5e4 + np.zeros(shape),
      'u850': u850,
  }


def _member_offsets(quarter: int) -> dict[str, np.ndarray]:
  """Each member's departure from ERA5, of shape (members, lon, lat)."""
  members = np.arange(_MEMBERS)[:, None, None]
  grid = np.zeros((1, len(_LONGITUDE), len(_LATITUDE)))
  box = np.zeros_like(grid, bool)
  box[0][np.ix_(*_IN_BOX)] = True
  return {
      # Uniform: global mean drift (member + 1) * 0.1 * (quarter + 1).
      't850': (members + 1) * 0.1 * (quarter + 1) + grid,
      # Uniform: time-mean RMSE 10 * (member + 1).
      'z500': 10.0 * (members + 1) + grid,
      # The trade wind box only: 1 m/s per member.
      'u850': np.where(box, members + 1.0, 0.0),
  }


def _member_maps(era5, quarters) -> list[dict[str, np.ndarray]]:
  """The members' maps at each output, of shape (batch 1, members, lon, lat)."""
  outputs = []
  for i, quarter in enumerate(quarters):
    offsets = _member_offsets(min(quarter, 3))
    maps = {k: era5[k][i][None] + offsets[k] for k in era5}
    if i >= _FIRST_NON_FINITE:
      maps['t850'][2] = np.nan
    outputs.append({k: v[None].astype(np.float32) for k, v in maps.items()})
  return outputs


def _datasets(era5) -> dict[str, xarray.Dataset]:
  """ERA5 as a dataset, with levels and an extra time before and after."""
  times = np.concatenate([
      [_SCHEDULE.start],
      _SCHEDULE.times(),
      [_SCHEDULE.times()[-1] + _SCHEDULE.interval],
  ])

  def stacked(below, above):
    values = np.stack([below, above], axis=1)
    pad = np.full_like(values[:1], np.nan)
    return np.concatenate([pad, values, pad])

  dims = ('time', 'level', 'longitude', 'latitude')
  data = {
      'temperature': (dims, stacked(era5['t850'] - 30, era5['t850'])),
      'geopotential': (dims, stacked(era5['z500'], era5['z500'] - 4e4)),
      'u_component_of_wind': (dims, stacked(era5['u850'] * 2, era5['u850'])),
  }
  dataset = xarray.Dataset(
      data,
      coords={
          'time': times,
          'level': _LEVELS,
          'longitude': _LONGITUDE,
          'latitude': _LATITUDE,
      },
  )
  # Stored with latitude before longitude, which the statistics transpose.
  return {
      'era5:pressure': dataset.transpose(
          'time', 'level', 'latitude', 'longitude'
      )
  }


def _accumulate(outputs, quarters, reference):
  acc = free_run.zeros_accumulator(
      (1, _MEMBERS), _STATISTICS, _SCHEDULE.quarter_count()
  )
  device_reference = free_run.device_reference(reference)

  @jax.jit
  def add(acc, maps, quarter):
    finite = jnp.all(
        jnp.stack([jnp.isfinite(m).all(axis=(-2, -1)) for m in maps.values()]),
        axis=0,
    )
    return free_run.accumulate(
        acc, finite, maps, quarter, device_reference, _STATISTICS
    )

  for maps, quarter in zip(outputs, quarters):
    acc = add(acc, maps, quarter)
  return jax.device_get(acc)


class ScheduleTest(absltest.TestCase):

  def test_quarters_of_2020(self):
    quarters = _SCHEDULE.quarters()
    self.assertEqual(_SCHEDULE.quarter_count(), 4)
    np.testing.assert_array_equal(np.bincount(quarters), [90, 91, 92, 92, 1])
    np.testing.assert_array_equal(_SCHEDULE.quarter_ends(), [90, 181, 273, 365])

  def test_year_of_6_hourly_outputs(self):
    # The free run of the sweep: the quarters of the report's figures.
    schedule = free_run.Schedule(
        start=np.datetime64('2020-01-01T00', 's'),
        interval=np.timedelta64(6, 'h'),
        outputs=366 * 4,
        chunk_outputs=30 * 4,
    )
    times = schedule.times()
    self.assertEqual(times[0], np.datetime64('2020-01-01T06'))
    self.assertEqual(times[-1], np.datetime64('2021-01-01T00'))
    np.testing.assert_array_equal(
        np.bincount(schedule.quarters()),
        [4 * 91 - 1, 4 * 91, 4 * 92, 4 * 92, 1],
    )
    chunks = schedule.chunks()
    self.assertEqual(chunks[0], (0, 120))
    self.assertEqual(chunks[-1], (1440, 24))
    self.assertEqual(sum(count for _, count in chunks), 1464)

  def test_short_run_has_fewer_quarters(self):
    schedule = free_run.Schedule(
        start=np.datetime64('2020-03-31T00', 's'),
        interval=np.timedelta64(6, 'h'),
        outputs=8,
        chunk_outputs=3,
    )
    self.assertEqual(schedule.quarter_count(), 2)
    np.testing.assert_array_equal(schedule.quarters(), [0, 0, 0, 1, 1, 1, 1, 1])
    self.assertEqual(schedule.chunks(), [(0, 3), (3, 3), (6, 2)])


class StatisticsTest(absltest.TestCase):

  def test_area_mean_matches_offline_definition(self):
    # ngcm_tools.free_run.area_mean: values times cos(latitude) normalized to
    # mean 1 over the latitudes, averaged over longitude and latitude.
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2, len(_LONGITUDE), len(_LATITUDE)))
    cos = np.cos(np.deg2rad(_LATITUDE))
    expected = (values * cos / cos.mean()).mean(axis=(1, 2))
    actual = free_run.area_mean(values, free_run.area_weights(_LATITUDE))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)

  def test_trade_wind_box_includes_its_edges(self):
    lon, lat = _STATISTICS.box_masks()
    np.testing.assert_array_equal(_LONGITUDE[lon], np.arange(160.0, 255.0, 5))
    np.testing.assert_array_equal(_LATITUDE[lat], [-2.5, 2.5])
    u = np.zeros((len(_LONGITUDE), len(_LATITUDE)))
    u[np.ix_(lon, lat)] = -7.0
    values = _STATISTICS.series_values({'t850': u, 'u850': u})
    self.assertAlmostEqual(values[free_run.TRADE_WIND], -7.0)

  def test_no_points_in_box_raises(self):
    with self.assertRaisesRegex(ValueError, 'trade-wind box'):
      free_run.Statistics(
          fields=_FIELDS,
          drift=(),
          time_mean_rmse=(),
          trade_wind='u850',
          longitude=np.array([0.0, 90.0]),
          latitude=np.array([-45.0, 45.0]),
      )

  def test_unknown_field_raises(self):
    with self.assertRaisesRegex(ValueError, 'unknown fields'):
      free_run.Statistics(
          fields=_FIELDS,
          drift=('q700',),
          time_mean_rmse=(),
          trade_wind=None,
          longitude=_LONGITUDE,
          latitude=_LATITUDE,
      )


class MetricsTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    era5 = _era5()
    cls.reference = free_run.reference_statistics(
        _datasets(era5), _STATISTICS, _SCHEDULE
    )
    quarters = _SCHEDULE.quarters()
    accumulator = _accumulate(
        _member_maps(era5, quarters), quarters, cls.reference
    )
    cls.values = free_run.metric_values(
        'free_run',
        accumulator,
        _MEMBERS,
        cls.reference,
        _SCHEDULE,
        _STATISTICS,
    )

  def test_reference(self):
    era5 = _era5()
    quarters = _SCHEDULE.quarters()
    t850 = era5['t850'][:, 0, 0]
    np.testing.assert_allclose(
        self.reference.quarter_means['t850'],
        [t850[quarters == q].mean() for q in range(4)],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        self.reference.quarter_means[free_run.TRADE_WIND], [-6.0] * 4
    )
    np.testing.assert_allclose(
        self.reference.time_means['u850'], era5['u850'][0]
    )

  def test_days_finite(self):
    # Days from the start to the last finite output, one output a day.
    self.assertEqual(self.values['free_run.days_finite/member0'], 366.0)
    self.assertEqual(self.values['free_run.days_finite/member1'], 366.0)
    self.assertEqual(
        self.values['free_run.days_finite/member2'], _FIRST_NON_FINITE
    )
    self.assertEqual(self.values['free_run.days_finite_min'], 200.0)
    self.assertEqual(self.values['free_run.members_finite'], 2.0)

  def test_t850_drift_by_quarter(self):
    for q in range(4):
      # Member 2 is finite over the first two quarters only.
      members = [0, 1, 2] if q < 2 else [0, 1]
      drifts = [(m + 1) * 0.1 * (q + 1) for m in members]
      key = f'free_run.t850_drift_q{q + 1}'
      with self.subTest(quarter=q + 1):
        self.assertAlmostEqual(self.values[key], np.mean(drifts), places=4)
        self.assertAlmostEqual(self.values[f'{key}_min'], min(drifts), places=4)
        self.assertAlmostEqual(self.values[f'{key}_max'], max(drifts), places=4)
    self.assertNotIn('free_run.t850_drift_q5', self.values)

  def test_time_mean_rmse(self):
    # Members 0 and 1 are finite over the year. Their mean z500 is 10 and 20
    # above ERA5's everywhere.
    self.assertAlmostEqual(
        self.values['free_run.time_mean_rmse/z500'], 15.0, places=2
    )
    # Their mean t850 is above ERA5's by the mean of their quarterly drifts,
    # weighted by the outputs of each quarter, and 0.4 on the last day.
    counts = np.array([90, 91, 92, 92, 1])
    factors = np.array([1, 2, 3, 4, 4]) * 0.1
    rmse = [(m + 1) * (counts * factors).sum() / 366 for m in (0, 1)]
    self.assertAlmostEqual(
        self.values['free_run.time_mean_rmse/t850'], np.mean(rmse), places=4
    )
    # Their u850 is 1 and 2 m/s faster in the box only: the root of the box's
    # share of area-weighted grid points, times the offset.
    weights = free_run.area_weights(_LATITUDE)
    share = (_IN_BOX[0][:, None] * _IN_BOX[1] * weights).mean()
    self.assertAlmostEqual(
        self.values['free_run.time_mean_rmse/u850'],
        1.5 * np.sqrt(share),
        places=5,
    )

  def test_trade_wind_by_quarter(self):
    for q in range(4):
      members = [0, 1, 2] if q < 2 else [0, 1]
      with self.subTest(quarter=q + 1):
        self.assertAlmostEqual(
            self.values[f'free_run.trade_wind_q{q + 1}'],
            -6.0 + np.mean([m + 1 for m in members]),
            places=5,
        )
        self.assertEqual(
            self.values[f'free_run.trade_wind_q{q + 1}_era5'], -6.0
        )

  def test_no_finite_members_give_nan(self):
    accumulator = free_run.zeros_accumulator(
        (1, _MEMBERS), _STATISTICS, _SCHEDULE.quarter_count()
    )
    values = free_run.metric_values(
        'free_run',
        jax.device_get(accumulator),
        _MEMBERS,
        self.reference,
        _SCHEDULE,
        _STATISTICS,
    )
    self.assertEqual(values['free_run.days_finite_min'], 0.0)
    self.assertEqual(values['free_run.members_finite'], 0.0)
    self.assertTrue(np.isnan(values['free_run.t850_drift_q1']))
    self.assertTrue(np.isnan(values['free_run.time_mean_rmse/z500']))
    self.assertTrue(np.isnan(values['free_run.trade_wind_q4']))
    self.assertEqual(values['free_run.trade_wind_q4_era5'], -6.0)


class CollectiveCountsTest(absltest.TestCase):

  def test_collective_counts(self):
    hlo = """
      %a = f32[8] all-gather(f32[2] %x), dimensions={0}
      %b = f32[2] all-reduce-start(f32[2] %y), to_apply=%sum
      %c = f32[2] all-reduce-done(f32[2] %b)
      %d = f32[2] add(f32[2] %x, f32[2] %y)
    """
    counts = free_run.collective_counts(hlo)
    self.assertEqual(counts['all-gather'], 1)
    self.assertEqual(counts['all-reduce'], 1)
    self.assertEqual(sum(counts.values()), 2)

  def test_collective_sources(self):
    hlo = """
      %a = f32[8] all-gather(f32[2] %x), dimensions={0}, metadata={op_name="jit(f)/scan/all_gather" source_file="/a/model.py" source_line=12}
      %b = f32[2] all-reduce-start(f32[2] %y), to_apply=%sum
      %c = f32[2] all-reduce-done(f32[2] %b)
      %d = f32[2] add(f32[2] %x, f32[2] %y), metadata={op_name="jit(f)/add"}
      %e = f32[8] all-gather(f32[2] %y), dimensions={0}
    """
    self.assertEqual(
        free_run.collective_sources(hlo),
        [
            'all-gather: jit(f)/scan/all_gather at /a/model.py:12',
            'all-reduce: no op_name',
            'all-gather: no op_name',
        ],
    )
    self.assertLen(free_run.collective_sources(hlo, limit=1), 1)


if __name__ == '__main__':
  absltest.main()
