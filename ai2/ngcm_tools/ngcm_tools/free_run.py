"""Year-long free runs of an atmosphere model from ERA5, forced by ERA5's observed sea surface, to test its stability.

A run (`run_seed`) assimilates ERA5 at a start time and advances the model 6 h at a time, given ERA5's 6-hourly sea
surface temperature and sea ice as its dynamic inputs, until a given number of days or the first 6-hourly output
that is not finite, whichever comes first. A `FreeRunner` advances a model several days per jitted call (a chunk),
carrying its state from chunk to chunk: `TrainingCheckpointRunner` a demo-config training checkpoint, through terrax's
inference API; `ReleasedRunner` Google's released NeuralGCM, through neuralgcm's legacy API. Each gives at every
6-hourly output whether every field it observed is finite, and the maps of `FIELDS` it has.

A `TrainingCheckpointRunner` made with `full_outputs` also gives every field it observed at every output (`Chunk.full`),
and its modal prognostics; `RecentOutputs` keeps the last days of them on the host, to write the state a run was in
before it went non-finite (`run_seed`'s `recent`).

A `TrainingCheckpointRunner` made with `track_state` also gives, at every output, a small record of where its state
drifts (`Chunk.track`, see `StateTrack`): the grid-scale part of its divergence (`NOISE_HIGH_WAVENUMBER` and up) and
its temperature's global and zonal means on every sigma level and, as observed, on ERA5's pressure levels.
`StateTrack` keeps them on the host for the whole run, and `era5_temperature_track` gives ERA5's at the same times.

A `TrainingCheckpointRunner` made with `fluxes`, of a model with learned flux diagnostics (`flux_diagnostics`), also
gives the maps of its 6-hour-mean surface and top-of-atmosphere fluxes (`FLUX_FIELDS`); they are outputs only, not
checked for being finite.

`Diagnostics` reduces those maps to the run's time series, area-weighted global means of `SERIES_FIELDS`, of the
`FLUX_FIELDS` it has and of the 850 hPa zonal wind over `TRADE_WIND_BOX`, to monthly-mean maps of `MAP_FIELDS` and the
`FLUX_FIELDS` it has and, if asked, to daily-mean maps of fields it has. `era5_diagnostics` gives the same of ERA5
over the same times, to read the run's drift against, its fluxes from the ERA5 flux store the model trained on.
"""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import logging
import time
from typing import Any

import coordax
import jax
import jax.numpy as jnp
import neuralgcm
from ngcm_tools import flux_diagnostics
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import metrics
from ngcm_tools.scoring import wandb_logging
import numpy as np
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import xarray_utils
import xarray

OUTPUT_HOURS = 6
_OUTPUT_INTERVAL = np.timedelta64(OUTPUT_HOURS, 'h')
TIME_DIM = 'time'
MONTH_DIM = 'month'
FINITE = 'finite'
# the fields a run is read by, by their logged names (`fields.Field.name`)
FIELDS = {
    field.name: field
    for field in (
        fields.Field(fields.TEMPERATURE, 850),
        fields.Field(fields.GEOPOTENTIAL, 500),
        fields.Field(fields.U_WIND, 850),
        fields.Field(fields.PRECIPITATION),
        fields.Field(fields.TEMPERATURE_2M),
    )
}
# the fields whose area-weighted global mean is in the time series, where the model has them
SERIES_FIELDS = ('t850', 'z500', 'tp6h', 't2m')
# the fields whose monthly-mean maps are written
MAP_FIELDS = ('t850', 'z500', 'u850', 'tp6h')
# a flux-diagnostics model's learned fluxes, ACE2-ERA5's names: each the mean over the 6 h ending at its output, in
# `FLUX_UNITS`, positive in the direction its name gives (`FLUX_SIGN`)
FLUX_FIELDS = flux_diagnostics.FLUX_VARS
FLUX_UNITS = 'W m-2'
FLUX_SIGN = {
    name: 'positive downward' if name.startswith('D') else 'positive upward'
    for name in FLUX_FIELDS
}
# the equatorial Pacific trade winds: 850 hPa zonal wind averaged over 5S-5N, 160-250E
TRADE_WIND_FIELD = 'u850'
TRADE_WIND_BOX = {'latitude': (-5.0, 5.0), 'longitude': (160.0, 250.0)}
TRADE_WIND_SERIES = 'u850_trade_wind_box'
# `track_state`: the total wavenumber the grid-scale part starts at, and the half-width (degrees) of the equatorial band
NOISE_HIGH_WAVENUMBER = 42
NOISE_EQUATORIAL_LATITUDE = 10.0
# `track_state`: the sigma levels whose temperature maps are kept, once a day: the top level and those nearest
# 200, 500 and 850 hPa over a 1000 hPa surface, of the demo's 32 equally spaced levels
TRACK_MAP_SIGMA_LEVELS = (0, 6, 15, 27)
DAY_DIM = 'day'


def _attrs(name: str) -> dict[str, str]:
  """The netCDF attributes of a field of `FIELDS` or `FLUX_FIELDS`."""
  if name in FLUX_FIELDS:
    return {
        'units': FLUX_UNITS,
        'cell_methods': 'time: mean over the 6 h ending at each output',
        'sign_convention': FLUX_SIGN[name],
    }
  return {'units': FIELDS[name].units}


@dataclasses.dataclass(frozen=True)
class Chunk:
  """A model's 6-hourly outputs over a chunk of a run.

  Attributes:
    finite: (steps,) whether every field the model observed at each output is finite.
    maps: each field's maps, (steps, longitude, latitude), by its name in `FIELDS`.
    full: if the runner gives them, every field it observed at each output, by its ERA5 variable name: pressure-level
      ones (steps, pressure, longitude, latitude), on ERA5's 37 levels, surface ones (steps, longitude, latitude);
      and its modal prognostics, by `MODAL_PREFIX` and their name: (steps, sigma, m, l) or (steps, m, l).
    track: if the runner gives them, `StateTrack`'s record of each output, by its names.
  """

  finite: np.ndarray
  maps: Mapping[str, np.ndarray]
  full: Mapping[str, np.ndarray] = dataclasses.field(default_factory=dict)
  track: Mapping[str, np.ndarray] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    for name, values in {**self.maps, **self.full, **self.track}.items():
      if values.shape[0] != self.finite.shape[0]:
        raise ValueError(
            f'{name} has {values.shape[0]} outputs, the finite flags'
            f' {self.finite.shape[0]}'
        )

  def head(self, count: int) -> 'Chunk':
    """The chunk's first `count` outputs."""
    return Chunk(
        self.finite[:count],
        {name: values[:count] for name, values in self.maps.items()},
        {name: values[:count] for name, values in self.full.items()},
        {name: values[:count] for name, values in self.track.items()},
    )


class FreeRunner(abc.ABC):
  """A model that runs freely from ERA5, a chunk of 6-hourly outputs at a time."""

  @property
  @abc.abstractmethod
  def names(self) -> tuple[str, ...]:
    """The fields of `FIELDS` its chunks hold."""

  @abc.abstractmethod
  def initialize(self, start: pd.Timestamp, seed: int) -> Any:
    """The model's state from ERA5 at `start`, its random processes seeded with `seed`."""

  @abc.abstractmethod
  def advance(
      self, state: Any, chunk_start: pd.Timestamp, steps: int
  ) -> tuple[Any, Chunk]:
    """`state`, at `chunk_start`, advanced `steps` outputs of 6 h, and the outputs at each, from 6 h on."""


@dataclasses.dataclass(frozen=True)
class SeedOutcome:
  """How far one seed's run got.

  Attributes:
    seed: the seed.
    hours_run: the hours from the start to the last output checked.
    first_non_finite_hour: the hour of the first output that was not finite, or None if every one was finite.
  """

  seed: int
  hours_run: int
  first_non_finite_hour: int | None

  @property
  def days_finite(self) -> float:
    """The days from the start to the last output that was finite."""
    if self.first_non_finite_hour is None:
      return self.hours_run / 24
    return (self.first_non_finite_hour - OUTPUT_HOURS) / 24

  def to_json(self) -> dict[str, Any]:
    return {
        'hours_run': self.hours_run,
        'first_non_finite_hour': self.first_non_finite_hour,
        'days_finite': self.days_finite,
    }


def area_mean(
    values: np.ndarray, latitude: np.ndarray, axes: tuple[int, int] = (-2, -1)
) -> np.ndarray:
  """The mean of `values` over its longitude and latitude axes (`axes`, latitude last), weighted by cos(latitude)
  as the scores are (`metrics.area_weights`)."""
  weights = metrics.area_weights(xarray.DataArray(latitude)).values
  longitude_axis, latitude_axis = axes
  shape = [1] * values.ndim
  shape[latitude_axis] = len(latitude)
  return (values * weights.reshape(shape)).mean(
      axis=(longitude_axis, latitude_axis)
  )


def _box(coordinate: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
  low, high = bounds
  return (coordinate >= low) & (coordinate <= high)


class Diagnostics:
  """A run's time series and monthly-mean maps, and optionally daily-mean maps, accumulated chunk by chunk."""

  def __init__(
      self,
      longitude: np.ndarray,
      latitude: np.ndarray,
      names: Sequence[str],
      daily_names: Sequence[str] = (),
  ):
    """`names` are the fields of `FIELDS` and `FLUX_FIELDS` the run has, on the grid of `longitude` and `latitude`;
    `daily_names` those of them whose daily-mean maps are kept."""
    unknown = set(names) - set(FIELDS) - set(FLUX_FIELDS)
    if unknown:
      raise ValueError(
          f'unknown fields {sorted(unknown)}; known: {list(FIELDS)} and'
          f' {list(FLUX_FIELDS)}'
      )
    if set(daily_names) - set(names):
      raise ValueError(
          f'daily maps of {sorted(set(daily_names) - set(names))}, which the'
          ' run does not have'
      )
    self.longitude = np.asarray(longitude)
    self.latitude = np.asarray(latitude)
    self.names = tuple(names)
    self.daily_names = tuple(daily_names)
    self._in_box = (
        _box(self.longitude, TRADE_WIND_BOX['longitude'])[:, None],
        _box(self.latitude, TRADE_WIND_BOX['latitude'])[None, :],
    )
    self._times: list[np.ndarray] = []
    self._finite: list[np.ndarray] = []
    self._series: dict[str, list[np.ndarray]] = {
        name: [] for name in self._series_names
    }
    self._sums: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
    self._counts: dict[pd.Timestamp, int] = {}
    self._daily_sums: dict[pd.Timestamp, dict[str, np.ndarray]] = {}
    self._daily_counts: dict[pd.Timestamp, int] = {}

  @property
  def _series_names(self) -> tuple[str, ...]:
    names = [name for name in SERIES_FIELDS + FLUX_FIELDS if name in self.names]
    if TRADE_WIND_FIELD in self.names:
      names.append(TRADE_WIND_SERIES)
    return tuple(names)

  @property
  def _map_names(self) -> tuple[str, ...]:
    return tuple(
        name for name in MAP_FIELDS + FLUX_FIELDS if name in self.names
    )

  def _accumulate(
      self,
      sums: dict[pd.Timestamp, dict[str, np.ndarray]],
      counts: dict[pd.Timestamp, int],
      periods: pd.DatetimeIndex,
      chunk: Chunk,
      names: Sequence[str],
  ) -> None:
    """Adds the finite outputs of `chunk` to the sums and counts of the period each is in (`periods`)."""
    for period in periods.unique():
      selected = np.asarray((periods == period) & chunk.finite)
      if not selected.any():
        continue
      period_sums = sums.setdefault(
          period,
          {
              name: np.zeros((len(self.longitude), len(self.latitude)))
              for name in names
          },
      )
      for name in period_sums:
        period_sums[name] += chunk.maps[name][selected].sum(axis=0)
      counts[period] = counts.get(period, 0) + int(selected.sum())

  def _trade_wind(self, u850: np.ndarray) -> np.ndarray:
    longitudes, latitudes = self._in_box
    box = u850[:, longitudes[:, 0], :][:, :, latitudes[0]]
    return area_mean(box, self.latitude[latitudes[0]])

  def add(self, times: pd.DatetimeIndex, chunk: Chunk) -> None:
    """Adds `chunk`'s outputs, at `times`; outputs that are not finite are left out of the monthly means."""
    if len(times) != len(chunk.finite):
      raise ValueError(f'{len(times)} times for {len(chunk.finite)} outputs')
    missing = set(self.names) - set(chunk.maps)
    if missing:
      raise ValueError(f'the chunk has no {sorted(missing)}')
    self._times.append(np.asarray(times.values))
    self._finite.append(np.asarray(chunk.finite, dtype=bool))
    for name in self._series_names:
      if name == TRADE_WIND_SERIES:
        values = self._trade_wind(chunk.maps[TRADE_WIND_FIELD])
      else:
        values = area_mean(chunk.maps[name], self.latitude)
      self._series[name].append(values)
    months = times.to_period('M').to_timestamp()
    self._accumulate(self._sums, self._counts, months, chunk, self._map_names)
    if self.daily_names:
      # the day each output's 6 h end in: 06, 12 and 18 UTC of that day and 00 UTC of the next
      days = (times - pd.Timedelta(hours=OUTPUT_HOURS)).floor('D')
      self._accumulate(
          self._daily_sums, self._daily_counts, days, chunk, self.daily_names
      )

  def series(self) -> xarray.Dataset:
    """The 6-hourly time series: each field's global mean, the trade-wind box mean and `FINITE`."""
    times = (
        np.concatenate(self._times)
        if self._times
        else np.array([], 'datetime64[ns]')
    )
    data = {
        FINITE: (
            TIME_DIM,
            np.concatenate(self._finite)
            if self._finite
            else np.array([], bool),
        )
    }
    for name, values in self._series.items():
      data[name] = (
          TIME_DIM,
          np.concatenate(values) if values else np.array([], np.float32),
      )
    dataset = xarray.Dataset(data, coords={TIME_DIM: times})
    for name in SERIES_FIELDS + FLUX_FIELDS:
      if name in dataset:
        dataset[name].attrs.update(
            _attrs(name), long_name=f'area-weighted global mean {name}'
        )
    if TRADE_WIND_SERIES in dataset:
      dataset[TRADE_WIND_SERIES].attrs.update(
          units='m s-1',
          long_name='area-weighted mean 850 hPa zonal wind, 5S-5N, 160-250E',
      )
    return dataset

  def _mean_maps(
      self,
      sums: dict[pd.Timestamp, dict[str, np.ndarray]],
      counts: dict[pd.Timestamp, int],
      dim: str,
      names: Sequence[str],
  ) -> xarray.Dataset:
    periods = sorted(sums)
    coords = {
        dim: np.array(periods, 'datetime64[ns]'),
        'longitude': self.longitude,
        'latitude': self.latitude,
    }
    data = {}
    for name in names:
      values = (
          np.stack([sums[period][name] / counts[period] for period in periods])
          if periods
          else np.zeros((0, len(self.longitude), len(self.latitude)))
      )
      data[name] = (
          (dim, 'longitude', 'latitude'),
          values.astype(np.float32),
          _attrs(name),
      )
    data['n_outputs'] = (
        dim,
        np.array([counts[period] for period in periods], int),
    )
    return xarray.Dataset(data, coords=coords)

  def monthly_maps(self) -> xarray.Dataset:
    """The monthly mean maps of `MAP_FIELDS` and the `FLUX_FIELDS` the run has over the finite outputs, with each
    month's count of them. An output is in the month of its time."""
    return self._mean_maps(self._sums, self._counts, MONTH_DIM, self._map_names)

  def daily_maps(self) -> xarray.Dataset:
    """The daily mean maps of `daily_names` over the finite outputs, with each day's count of them. An output is in
    the day its 6 h end in, so a day's 4 outputs, 06 UTC to 00 UTC of the next day, cover it whole for 6-hour means.
    """
    return self._mean_maps(
        self._daily_sums, self._daily_counts, DAY_DIM, self.daily_names
    )


MODAL_PREFIX = 'modal_'
_PRESSURE_DIMS = ('pressure', 'longitude', 'latitude')
_SURFACE_DIMS = ('longitude', 'latitude')
_MODAL_DIMS = ('sigma', 'm', 'l')


class RecentOutputs:
  """The full fields (`Chunk.full`) of a run's last `steps` outputs, kept on the host."""

  def __init__(self, steps: int):
    if steps < 1:
      raise ValueError(f'steps must be at least 1, got {steps}')
    self.steps = steps
    self._times = np.array([], 'datetime64[ns]')
    self._finite = np.array([], bool)
    self._full: dict[str, np.ndarray] = {}

  def add(self, times: pd.DatetimeIndex, chunk: Chunk) -> None:
    """Adds `chunk`'s outputs, at `times`, dropping all but the last `steps`."""
    if not chunk.full:
      raise ValueError('the chunk has no full fields; run with full_outputs')
    if len(times) != len(chunk.finite):
      raise ValueError(f'{len(times)} times for {len(chunk.finite)} outputs')
    if self._full and set(chunk.full) != set(self._full):
      raise ValueError(
          f'the chunk has {sorted(chunk.full)}, earlier ones'
          f' {sorted(self._full)}'
      )
    self._times = np.concatenate([self._times, np.asarray(times.values)])[
        -self.steps :
    ]
    self._finite = np.concatenate([self._finite, chunk.finite])[-self.steps :]
    self._full = {
        name: (
            np.concatenate([self._full[name], values])
            if name in self._full
            else np.asarray(values)
        )[-self.steps :]
        for name, values in chunk.full.items()
    }

  def __len__(self) -> int:
    return len(self._times)

  def dataset(
      self, longitude: np.ndarray, latitude: np.ndarray
  ) -> xarray.Dataset:
    """The outputs kept, on ERA5's 37 pressure levels (hPa) and the grid of `longitude` and `latitude`, with
    `FINITE`.

    The modal prognostics keep the model's spectral layout: `m` indexes its zonal wavenumbers' cosine and sine
    coefficients, `l` the total wavenumber.
    """
    data = {FINITE: ((TIME_DIM,), self._finite.copy())}
    for name, values in self._full.items():
      if name.startswith(MODAL_PREFIX):
        dims = _MODAL_DIMS[-(values.ndim - 1) :]
      else:
        dims = _PRESSURE_DIMS if values.ndim == 4 else _SURFACE_DIMS
      data[name] = ((TIME_DIM, *dims), values)
    return xarray.Dataset(
        data,
        coords={
            TIME_DIM: self._times.copy(),
            'pressure': coordinates.PressureLevels.with_era5_levels().centers,
            'longitude': np.asarray(longitude),
            'latitude': np.asarray(latitude),
        },
    )


class StateTrack:
  """A run's `Chunk.track` at every output, kept on the host; the temperature maps once a day (at 00 UTC).

  Its dataset holds:
    `divergence_power` (time, sigma, l): the sum over zonal wavenumbers of the squared modal divergence coefficients,
      in the model's nondimensional units;
    `divergence_power_high` (time, sigma): its sum over l >= `NOISE_HIGH_WAVENUMBER`;
    `equatorial_share_high` (time): the cos-latitude-weighted share of sigma level 0's l >= `NOISE_HIGH_WAVENUMBER`
      divergence variance within `NOISE_EQUATORIAL_LATITUDE` of the equator;
    `divergence_high_sigma0` (time, longitude, latitude): that part of sigma level 0's divergence;
    `temperature_sigma_global_mean` (time, sigma) and `temperature_sigma_zonal_mean` (time, sigma, latitude): the
      cos-latitude-weighted global mean and the zonal mean of the modal temperature prognostic on the grid, as the
      model keeps it;
    `temperature_global_mean` (time, pressure) and `temperature_zonal_mean` (time, pressure, latitude): the same of
      its observed temperature on ERA5's 37 pressure levels (K), as `era5_temperature_track` gives ERA5's;
    `temperature_sigma_map` (day, map_sigma, longitude, latitude): the modal temperature on the grid at
      `TRACK_MAP_SIGMA_LEVELS`.
  """

  POWER = 'divergence_power'
  POWER_HIGH = 'divergence_power_high'
  EQUATORIAL_SHARE = 'equatorial_share_high'
  MAP = 'divergence_high_sigma0'
  T_SIGMA_GLOBAL = 'temperature_sigma_global_mean'
  T_SIGMA_ZONAL = 'temperature_sigma_zonal_mean'
  T_GLOBAL = 'temperature_global_mean'
  T_ZONAL = 'temperature_zonal_mean'
  T_SIGMA_MAP = 'temperature_sigma_map'
  DIMS = {
      POWER: ('sigma', 'l'),
      POWER_HIGH: ('sigma',),
      EQUATORIAL_SHARE: (),
      MAP: ('longitude', 'latitude'),
      T_SIGMA_GLOBAL: ('sigma',),
      T_SIGMA_ZONAL: ('sigma', 'latitude'),
      T_GLOBAL: ('pressure',),
      T_ZONAL: ('pressure', 'latitude'),
  }
  DAILY_DIMS = {T_SIGMA_MAP: ('map_sigma', 'longitude', 'latitude')}
  DAY_DIM = DAY_DIM

  def __init__(self):
    self._times: list[np.ndarray] = []
    self._days: list[np.ndarray] = []
    self._finite: list[np.ndarray] = []
    self._track: dict[str, list[np.ndarray]] = {
        name: [] for name in {**self.DIMS, **self.DAILY_DIMS}
    }

  def add(self, times: pd.DatetimeIndex, chunk: Chunk) -> None:
    """Adds `chunk`'s outputs, at `times`."""
    names = {**self.DIMS, **self.DAILY_DIMS}
    if set(chunk.track) != set(names):
      raise ValueError(
          f'the chunk tracks {sorted(chunk.track)}, not {sorted(names)}; run'
          ' with track_state'
      )
    if len(times) != len(chunk.finite):
      raise ValueError(f'{len(times)} times for {len(chunk.finite)} outputs')
    daily = np.asarray(times.hour == 0)
    self._times.append(np.asarray(times.values))
    self._days.append(np.asarray(times.values)[daily])
    self._finite.append(np.asarray(chunk.finite))
    for name, values in chunk.track.items():
      values = np.asarray(values)
      self._track[name].append(
          values[daily] if name in self.DAILY_DIMS else values
      )

  def dataset(
      self, longitude: np.ndarray, latitude: np.ndarray
  ) -> xarray.Dataset:
    """The outputs kept, on the grid of `longitude` and `latitude` and ERA5's 37 pressure levels (hPa)."""
    data = {FINITE: ((TIME_DIM,), np.concatenate(self._finite))}
    for name, dims in self.DIMS.items():
      data[name] = ((TIME_DIM, *dims), np.concatenate(self._track[name]))
    for name, dims in self.DAILY_DIMS.items():
      data[name] = ((self.DAY_DIM, *dims), np.concatenate(self._track[name]))
    return xarray.Dataset(
        data,
        coords={
            TIME_DIM: np.concatenate(self._times),
            self.DAY_DIM: np.concatenate(self._days),
            'map_sigma': np.asarray(TRACK_MAP_SIGMA_LEVELS),
            'pressure': coordinates.PressureLevels.with_era5_levels().centers,
            'longitude': np.asarray(longitude),
            'latitude': np.asarray(latitude),
        },
        attrs={
            'high_wavenumber': NOISE_HIGH_WAVENUMBER,
            'equatorial_latitude': NOISE_EQUATORIAL_LATITUDE,
        },
    )


def output_times(chunk_start: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
  """The times of a chunk's outputs: every 6 h after `chunk_start`, `steps` of them."""
  return pd.date_range(
      chunk_start + pd.Timedelta(hours=OUTPUT_HOURS),
      periods=steps,
      freq=f'{OUTPUT_HOURS}h',
  )


def run_seed(
    runner: FreeRunner,
    start: pd.Timestamp,
    seed: int,
    steps: int,
    chunk_steps: int,
    diagnostics: Diagnostics,
    on_chunk: Callable[[int, float], None] | None = None,
    recent: RecentOutputs | None = None,
    track: StateTrack | None = None,
) -> SeedOutcome:
  """Runs `runner` from ERA5 at `start` for `steps` outputs of 6 h, or to the first that is not finite.

  Args:
    runner: the model.
    start: the start time.
    seed: the seed of the model's random processes.
    steps: the number of 6-hourly outputs to run to.
    chunk_steps: the outputs per chunk, each one jitted call.
    diagnostics: what the outputs are added to, up to and including the first that is not finite.
    on_chunk: called after each chunk with its number of outputs and its wall time, in seconds.
    recent: what the outputs' full fields (`Chunk.full`) are added to, as `diagnostics`.
    track: what the outputs' `Chunk.track` are added to, as `diagnostics`.

  Returns:
    How far the run got.
  """
  if steps < 1 or chunk_steps < 1:
    raise ValueError(
        f'steps and chunk_steps must be at least 1, got {steps}, {chunk_steps}'
    )
  state = runner.initialize(start, seed)
  done = 0
  while done < steps:
    count = min(chunk_steps, steps - done)
    chunk_start = start + pd.Timedelta(hours=OUTPUT_HOURS * done)
    tic = time.time()
    state, chunk = runner.advance(state, chunk_start, count)
    if on_chunk is not None:
      on_chunk(count, time.time() - tic)
    times = output_times(chunk_start, count)
    bad = np.flatnonzero(~np.asarray(chunk.finite, dtype=bool))
    if bad.size:
      kept = int(bad[0]) + 1
      chunk = chunk.head(kept)
      diagnostics.add(times[:kept], chunk)
      if recent is not None:
        recent.add(times[:kept], chunk)
      if track is not None:
        track.add(times[:kept], chunk)
      hour = OUTPUT_HOURS * (done + kept)
      return SeedOutcome(seed, hours_run=hour, first_non_finite_hour=hour)
    diagnostics.add(times, chunk)
    if recent is not None:
      recent.add(times, chunk)
    if track is not None:
      track.add(times, chunk)
    done += count
  return SeedOutcome(
      seed, hours_run=OUTPUT_HOURS * steps, first_non_finite_hour=None
  )


def sea_surface(
    data: forecasts.Era5, start: pd.Timestamp, steps: int
) -> xarray.Dataset:
  """ERA5's `forecasts.SEA_SURFACE_VARIABLES` from `start` to the last output of a run of `steps`, NaN over land."""
  end = start + pd.Timedelta(hours=OUTPUT_HOURS * steps)
  return (
      data.surface[list(forecasts.SEA_SURFACE_VARIABLES)]
      .sel(time=slice(start, end))
      .compute()
  )


def _chunk_window(
    surface: xarray.Dataset, chunk_start: pd.Timestamp, steps: int
) -> xarray.Dataset:
  window = pd.date_range(
      chunk_start, periods=steps + 1, freq=f'{OUTPUT_HOURS}h'
  )
  return surface.sel(time=window)


def _all_finite(leaves: Sequence[jax.Array]) -> jax.Array:
  return jnp.all(
      jnp.stack([
          jnp.all(jnp.isfinite(leaf))
          for leaf in leaves
          if jnp.issubdtype(leaf.dtype, jnp.floating)
      ])
  )


_FULL = 'full'
_TRACK = 'track'


def _weighted_mean(zonal: jax.Array, latitude: np.ndarray) -> jax.Array:
  weights = np.cos(np.deg2rad(latitude))
  return jnp.sum(zonal * weights, axis=-1) / weights.sum()


def track_diagnostics(
    divergence: jax.Array,
    temperature: jax.Array,
    observed_temperature: jax.Array,
    ylm_map: Any,
    latitude: np.ndarray,
) -> dict[str, jax.Array]:
  """`StateTrack`'s record of one output (all of it, daily maps included).

  Args:
    divergence: the modal divergence prognostic, (sigma, m, l).
    temperature: the modal temperature prognostic, (sigma, m, l).
    observed_temperature: the temperature observed on ERA5's pressure levels, (pressure, longitude, latitude).
    ylm_map: the spectral mapping of the prognostics' grid.
    latitude: that grid's latitudes (degrees).
  """

  def to_nodal(modal: jax.Array) -> jax.Array:
    field = coordax.field(modal, ylm_map.ylm_grid)
    return ylm_map.to_nodal(field).order_as('longitude', 'latitude').data

  power = jnp.sum(jnp.square(divergence), axis=1)
  high = np.arange(divergence.shape[-1]) >= NOISE_HIGH_WAVENUMBER
  nodal = to_nodal(jnp.where(high, divergence[0], 0.0))
  variance = jnp.square(nodal) * np.cos(np.deg2rad(latitude))
  equatorial = np.abs(latitude) <= NOISE_EQUATORIAL_LATITUDE
  sigma_temperature = jax.vmap(to_nodal)(temperature)
  sigma_zonal = sigma_temperature.mean(axis=1)
  observed_zonal = observed_temperature.mean(axis=1)
  return {
      StateTrack.POWER: power,
      StateTrack.POWER_HIGH: jnp.sum(power[:, high], axis=-1),
      StateTrack.EQUATORIAL_SHARE: jnp.sum(variance[:, equatorial]) / jnp.sum(
          variance
      ),
      StateTrack.MAP: nodal,
      StateTrack.T_SIGMA_GLOBAL: _weighted_mean(sigma_zonal, latitude),
      StateTrack.T_SIGMA_ZONAL: sigma_zonal,
      StateTrack.T_GLOBAL: _weighted_mean(observed_zonal, latitude),
      StateTrack.T_ZONAL: observed_zonal,
      StateTrack.T_SIGMA_MAP: sigma_temperature[
          np.asarray(TRACK_MAP_SIGMA_LEVELS)
      ],
  }


def _modal_prognostics(state: Any) -> dict[str, jax.Array]:
  """A terrax simulation state's floating-point prognostics of at least 2 dimensions, by `MODAL_PREFIX` and the
  name of the variable each is."""
  outputs = {}
  for path, leaf in jax.tree_util.tree_leaves_with_path(state.prognostics):
    if not (jnp.issubdtype(leaf.dtype, jnp.floating) and leaf.ndim >= 2):
      continue
    [name, *_] = [
        key.key
        for key in reversed(path)
        if isinstance(key, jax.tree_util.DictKey)
    ]
    outputs[MODAL_PREFIX + str(name)] = leaf
  return outputs


def _level_index(levels: np.ndarray, level: int) -> int:
  [index] = np.flatnonzero(np.isclose(np.asarray(levels), level))
  return int(index)


class TrainingCheckpointRunner(FreeRunner):
  """A demo-config model (`forecasts.model_from_training_checkpoint`) run through terrax's inference API.

  It assimilates the pressure-level ERA5 at the start and is observed every 6 h by its own ERA5 observation operators
  (`forecasts.training_queries`), as scoring runs it, with ERA5's sea surface temperature and sea ice as dynamic
  inputs, NaN over land as the trainer reads them. Each chunk is one jitted scan of `advance` and `observe`. With
  `fluxes` it is also observed by its flux operator (`flux_diagnostics.FLUX_DATA_KEY`) for `FLUX_FIELDS`, which do
  not count towards `Chunk.finite`, so a run's survival is judged on the same fields with or without them.
  """

  def __init__(
      self,
      model: api.InferenceModel,
      data: forecasts.Era5,
      surface: xarray.Dataset,
      full_outputs: bool = False,
      track_state: bool = False,
      fluxes: bool = False,
  ):
    """`surface` is `sea_surface` over the whole run; with `full_outputs` its chunks hold `Chunk.full`, with
    `track_state` `Chunk.track`, with `fluxes` the maps of `FLUX_FIELDS`."""
    self._model = model
    self._full_outputs = full_outputs
    self._track_state = track_state
    self._fluxes = fluxes
    ylm_map = model._dummy_model().model_ylm_map  # pylint: disable=protected-access
    track_latitude = np.asarray(ylm_map.lon_lat_grid.fields['latitude'].data)
    self._data = data
    self._surface = surface
    substeps = _OUTPUT_INTERVAL / np.timedelta64(model.timestep)
    if substeps != int(substeps) or substeps < 1:
      raise ValueError(
          f'the model step {model.timestep} does not divide {OUTPUT_HOURS} h'
      )
    self._substeps = int(substeps)
    queries = forecasts.training_queries()
    if fluxes:
      grid = coordinates.LonLatGrid.TL63()
      queries[flux_diagnostics.FLUX_DATA_KEY] = {
          name: grid for name in FLUX_FIELDS
      }
    levels = coordinates.PressureLevels.with_era5_levels().centers
    pressure_dims = ('pressure', 'longitude', 'latitude')
    surface_dims = ('longitude', 'latitude')

    def reduce(observation) -> dict[str, jax.Array]:
      checked = {
          key: values
          for key, values in observation.items()
          if key != flux_diagnostics.FLUX_DATA_KEY
      }
      leaves = [
          field.data
          for field in jax.tree.leaves(checked, is_leaf=coordax.is_field)
      ]
      outputs = {FINITE: _all_finite(leaves)}
      for name in self.names:
        if name in FLUX_FIELDS:
          outputs[name] = (
              observation[flux_diagnostics.FLUX_DATA_KEY][name]
              .order_as(*surface_dims)
              .data
          )
          continue
        field = FIELDS[name]
        if field.level is not None:
          values = observation['era5:pressure'][field.variable]
          values = values.order_as(*pressure_dims).data[
              _level_index(levels, field.level)
          ]
        else:
          operator = (
              'era5:precip'
              if field.variable == fields.PRECIPITATION
              else 'era5:surface'
          )
          values = (
              observation[operator][field.variable].order_as(*surface_dims).data
          )
        outputs[name] = values
      return outputs

    def full(observation, state) -> dict[str, jax.Array]:
      outputs = {
          variable: field.order_as(*pressure_dims).data
          for variable, field in observation['era5:pressure'].items()
      }
      for operator in ('era5:surface', 'era5:precip'):
        for variable, field in observation[operator].items():
          outputs[variable] = field.order_as(*surface_dims).data
      outputs.update(_modal_prognostics(state))
      return outputs

    def unroll(model, state, dynamic_inputs, steps):
      def output_step(state, _):
        def substep(state, _):
          return model.advance(state, dynamic_inputs), None

        state, _ = jax.lax.scan(substep, state, length=self._substeps)
        observation = model.observe(state, queries, dynamic_inputs)
        outputs = reduce(observation)
        if self._full_outputs:
          outputs[_FULL] = full(observation, state)
        if self._track_state:
          modal = _modal_prognostics(state)
          outputs[_TRACK] = track_diagnostics(
              modal[MODAL_PREFIX + 'divergence'],
              modal[MODAL_PREFIX + 'temperature'],
              observation['era5:pressure'][fields.TEMPERATURE]
              .order_as(*pressure_dims)
              .data,
              ylm_map,
              track_latitude,
          )
        return state, outputs

      return jax.lax.scan(output_step, state, length=steps)

    self._unroll = jax.jit(unroll, static_argnames='steps')

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(FIELDS) + (FLUX_FIELDS if self._fluxes else ())

  def _dynamic_inputs(self, chunk_start: pd.Timestamp, steps: int):
    return xarray_utils.model_dynamic_inputs_from_xarray(
        {
            'era5:ocean_surface': _chunk_window(
                self._surface, chunk_start, steps
            )
        },
        self._model,
    )

  def initialize(self, start: pd.Timestamp, seed: int) -> Any:
    pressure = (
        self._data.pressure[list(fields.PRESSURE_VARIABLES)]
        .sel(time=[start])
        .compute()
    )
    inputs = xarray_utils.model_inputs_from_xarray(
        {'era5:pressure': pressure}, self._model
    )
    return self._model.assimilate(
        inputs, self._dynamic_inputs(start, 1), jax.random.key(seed)
    )

  def advance(
      self, state: Any, chunk_start: pd.Timestamp, steps: int
  ) -> tuple[Any, Chunk]:
    state, outputs = self._unroll(
        self._model, state, self._dynamic_inputs(chunk_start, steps), steps
    )
    outputs = jax.device_get(outputs)
    full = outputs.pop(_FULL, {})
    track = outputs.pop(_TRACK, {})
    return state, Chunk(
        np.asarray(outputs.pop(FINITE)),
        {name: np.asarray(values) for name, values in outputs.items()},
        {name: np.asarray(values) for name, values in full.items()},
        {name: np.asarray(values) for name, values in track.items()},
    )


@dataclasses.dataclass(frozen=True)
class _ReleasedState:
  """A released model's state, and its cumulative precipitation then (m), which its 6 h precipitation is the
  difference of."""

  state: Any
  cumulative_precipitation: np.ndarray


class ReleasedRunner(FreeRunner):
  """Google's released NeuralGCM (`forecasts.load_released_model`), run as `forecasts.ReleasedModelForecaster`
  runs it: encoded from the pressure-level ERA5 at the start, with ERA5's sea surface temperature and sea ice as
  forcings, land NaNs filled from the nearest sea point. It has no 2 m temperature. Each chunk is one `unroll`, its
  outputs reduced as they are decoded.
  """

  _CUMULATIVE_PRECIPITATION = 'precipitation_cumulative_mean'

  def __init__(
      self,
      model: neuralgcm.PressureLevelModel,
      data: forecasts.Era5,
      surface: xarray.Dataset,
  ):
    """`surface` is `sea_surface` over the whole run."""
    self._model = model
    self._data = data
    self._surface = surface
    levels = model.data_coords.vertical.centers
    indices = {
        name: _level_index(levels, FIELDS[name].level)
        for name in self.names
        if FIELDS[name].level is not None
    }

    def reduce(state, forcings) -> dict[str, jax.Array]:
      outputs = model.decode(state, forcings)
      reduced = {
          FINITE: _all_finite(jax.tree.leaves(outputs)),
          self._CUMULATIVE_PRECIPITATION: outputs[
              self._CUMULATIVE_PRECIPITATION
          ][0],
      }
      for name, index in indices.items():
        reduced[name] = outputs[FIELDS[name].variable][index]
      return reduced

    # one function for the whole run, so `unroll`, static in it, compiles once per chunk length
    self._reduce = reduce

  @property
  def names(self) -> tuple[str, ...]:
    # it predicts no 2 m temperature
    return tuple(name for name in FIELDS if name != 't2m')

  def _forcings(self, surface: xarray.Dataset):
    return forecasts.released_forcings(self._model, surface)

  def initialize(self, start: pd.Timestamp, seed: int) -> _ReleasedState:
    model = self._model
    inputs = model.inputs_from_xarray(
        self._data.pressure[model.input_variables].sel(time=start).compute()
    )
    forcings = self._forcings(self._surface.sel(time=start))
    state = model.encode(inputs, forcings, jax.random.key(seed))
    cumulative = model.decode(state, forcings)[self._CUMULATIVE_PRECIPITATION]
    return _ReleasedState(state, np.asarray(jax.device_get(cumulative))[0])

  def advance(
      self, state: _ReleasedState, chunk_start: pd.Timestamp, steps: int
  ) -> tuple[_ReleasedState, Chunk]:
    advanced, outputs = self._model.unroll(
        state.state,
        self._forcings(_chunk_window(self._surface, chunk_start, steps)),
        steps=steps,
        timedelta=_OUTPUT_INTERVAL,
        start_with_input=False,
        post_process_fn=self._reduce,
    )
    outputs = jax.device_get(outputs)
    cumulative = np.asarray(outputs.pop(self._CUMULATIVE_PRECIPITATION))
    finite = np.asarray(outputs.pop(FINITE))
    maps = {name: np.asarray(values) for name, values in outputs.items()}
    maps['tp6h'] = np.diff(
        np.concatenate([state.cumulative_precipitation[None], cumulative]),
        axis=0,
    )
    return _ReleasedState(advanced, cumulative[-1]), Chunk(finite, maps)


def open_era5_fluxes(path: str, data: forecasts.Era5) -> xarray.Dataset:
  """ERA5's `FLUX_FIELDS` from the 6-hour-mean flux store at `path`, as a flux-diagnostics model trains on them
  (`flux_diagnostics.open_flux_targets`), lazily.

  Raises:
    ValueError: the store is not on the grid of `data`.
  """
  fluxes = flux_diagnostics.open_flux_targets(path)
  check_grid((fluxes.longitude.values, fluxes.latitude.values), data)
  return fluxes


def era5_chunk(
    data: forecasts.Era5,
    times: pd.DatetimeIndex,
    fluxes: xarray.Dataset | None = None,
) -> Chunk:
  """ERA5's maps of `FIELDS` at `times`, and of `FLUX_FIELDS` from `fluxes` (`open_era5_fluxes`) if given, as a
  chunk of a run."""
  maps = {}
  for name, field in FIELDS.items():
    store = {
        fields.PRECIPITATION: data.precipitation,
        fields.TEMPERATURE_2M: data.surface,
    }.get(field.variable, data.pressure)
    values = store[field.variable].sel(time=times)
    if field.level is not None:
      values = values.sel(level=field.level)
    maps[name] = values.transpose('time', 'longitude', 'latitude').values
  if fluxes is not None:
    selected = fluxes[list(FLUX_FIELDS)].sel(time=times).compute()
    for name in FLUX_FIELDS:
      maps[name] = (
          selected[name].transpose('time', 'longitude', 'latitude').values
      )
  return Chunk(np.ones(len(times), bool), maps)


def era5_diagnostics(
    data: forecasts.Era5,
    start: pd.Timestamp,
    steps: int,
    chunk_steps: int,
    fluxes: xarray.Dataset | None = None,
    daily_fluxes: bool = False,
) -> Diagnostics:
  """`Diagnostics` of ERA5 at the outputs of a run from `start` of `steps` outputs; with `fluxes`
  (`open_era5_fluxes`), of its `FLUX_FIELDS` too, and with `daily_fluxes` their daily-mean maps.
  """
  if daily_fluxes and fluxes is None:
    raise ValueError('daily_fluxes needs fluxes')
  diagnostics = Diagnostics(
      data.pressure.longitude.values,
      data.pressure.latitude.values,
      tuple(FIELDS) + (FLUX_FIELDS if fluxes is not None else ()),
      daily_names=FLUX_FIELDS if daily_fluxes else (),
  )
  for done in range(0, steps, chunk_steps):
    count = min(chunk_steps, steps - done)
    times = output_times(start + pd.Timedelta(hours=OUTPUT_HOURS * done), count)
    diagnostics.add(times, era5_chunk(data, times, fluxes))
  return diagnostics


def era5_temperature_track(
    data: forecasts.Era5,
    start: pd.Timestamp,
    steps: int,
    chunk_steps: int,
) -> xarray.Dataset:
  """ERA5's `StateTrack.T_GLOBAL` and `StateTrack.T_ZONAL` at a run's `steps` outputs from `start`."""
  temperature = data.pressure[fields.TEMPERATURE]
  latitude = temperature.latitude.values
  weights = np.cos(np.deg2rad(latitude))
  zonal = []
  done = 0
  while done < steps:
    count = min(chunk_steps, steps - done)
    times = output_times(start + pd.Timedelta(hours=OUTPUT_HOURS * done), count)
    values = (
        temperature.sel(time=times)
        .transpose(TIME_DIM, 'level', 'longitude', 'latitude')
        .values
    )
    zonal.append(values.mean(axis=2))
    done += count
  zonal = np.concatenate(zonal)
  return xarray.Dataset(
      {
          StateTrack.T_GLOBAL: (
              (TIME_DIM, 'pressure'),
              (zonal * weights).sum(axis=-1) / weights.sum(),
          ),
          StateTrack.T_ZONAL: ((TIME_DIM, 'pressure', 'latitude'), zonal),
      },
      coords={
          TIME_DIM: output_times(start, steps).values,
          'pressure': coordinates.PressureLevels.with_era5_levels().centers,
          'latitude': latitude,
      },
  )


def check_grid(
    runner_grid: tuple[np.ndarray, np.ndarray], data: forecasts.Era5
) -> None:
  """Raises if a model's (longitude, latitude) are not ERA5's."""
  for values, dim in zip(runner_grid, ('longitude', 'latitude')):
    if not np.allclose(values, data.pressure[dim].values, atol=1e-4):
      raise ValueError(f"the model's {dim} is not ERA5's TL63 {dim}")


def training_runner(
    model: api.Model,
    data: forecasts.Era5,
    surface: xarray.Dataset,
    full_outputs: bool = False,
    track_state: bool = False,
    fluxes: bool = False,
) -> TrainingCheckpointRunner:
  """A `TrainingCheckpointRunner` of `model`, whose observations are on ERA5's grid.

  Raises:
    ValueError: `fluxes`, but the model has no flux operator (`flux_diagnostics.FLUX_DATA_KEY`).
  """
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  if fluxes and flux_diagnostics.FLUX_DATA_KEY not in model.operators:
    raise ValueError(
        f'the model has no {flux_diagnostics.FLUX_DATA_KEY!r} operator to'
        f' observe fluxes by; its operators: {sorted(model.operators)}'
    )
  return TrainingCheckpointRunner(
      api.InferenceModel.from_model_api(model),
      data,
      surface,
      full_outputs,
      track_state,
      fluxes,
  )


def released_runner(
    model: neuralgcm.PressureLevelModel,
    data: forecasts.Era5,
    surface: xarray.Dataset,
) -> ReleasedRunner:
  """A `ReleasedRunner` of `model`, whose outputs are on ERA5's grid."""
  horizontal = model.data_coords.horizontal
  check_grid(
      (np.rad2deg(horizontal.longitudes), np.rad2deg(horizontal.latitudes)),
      data,
  )
  return ReleasedRunner(model, data, surface)


def log_seed_progress(seed: int) -> Callable[[int, float], None]:
  """An `on_chunk` for `run_seed` that logs each chunk's wall time per 6-hourly output."""
  outputs_so_far = [0]

  def on_chunk(count: int, seconds: float) -> None:
    outputs_so_far[0] += count
    logging.info(
        'seed %d: %d h run; this chunk %d outputs in %.1f s, %.3f s per 6 h',
        seed,
        OUTPUT_HOURS * outputs_so_far[0],
        count,
        seconds,
        seconds / count,
    )

  return on_chunk


def summary(
    config: Mapping[str, Any], outcomes: Sequence[SeedOutcome]
) -> dict[str, Any]:
  """`summary.json`: each seed's outcome, the fewest days any stayed finite, and the run's `config`."""
  return {
      'seeds': {str(outcome.seed): outcome.to_json() for outcome in outcomes},
      'min_days_finite': min(outcome.days_finite for outcome in outcomes),
      'config': dict(config),
  }


def wandb_rows(series: Mapping[str, xarray.Dataset]) -> list[dict[str, Any]]:
  """`series` (`Diagnostics.series`, by label: `seed{N}`, `era5`) as wandb rows, one per 6-hourly output, keyed
  `inference/<label>/weighted_mean/<field>` and `inference/<label>/finite`, against `wandb_logging.STEP_KEY`.
  """
  rows: dict[int, dict[str, Any]] = {}
  for label, dataset in series.items():
    for index in range(dataset.sizes[TIME_DIM]):
      step = index + 1
      row = rows.setdefault(
          step,
          {
              wandb_logging.STEP_KEY: step,
              wandb_logging.LEAD_KEY: OUTPUT_HOURS * step,
          },
      )
      for name, values in dataset.data_vars.items():
        value = values.values[index]
        if name == FINITE:
          row[f'inference/{label}/{FINITE}'] = int(value)
        else:
          row[f'inference/{label}/weighted_mean/{name}'] = float(value)
  return [rows[step] for step in sorted(rows)]


def log_to_wandb(
    run: Any,
    outcomes: Sequence[SeedOutcome],
    series: Mapping[str, xarray.Dataset],
) -> None:
  """Logs `series` (`wandb_rows`) and each seed's `days_finite/seed{N}` and their `min_days_finite` to `run`'s
  summary."""
  for row in wandb_rows(series):
    run.log(row)
  for outcome in outcomes:
    run.summary[f'days_finite/seed{outcome.seed}'] = outcome.days_finite
  run.summary['min_days_finite'] = min(
      outcome.days_finite for outcome in outcomes
  )
