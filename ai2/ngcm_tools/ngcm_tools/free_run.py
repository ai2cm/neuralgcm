"""Year-long free runs of an atmosphere model from ERA5, forced by ERA5's observed sea surface, to test its stability.

A run (`run_seed`) assimilates ERA5 at a start time and advances the model 6 h at a time, given ERA5's 6-hourly sea
surface temperature and sea ice as its dynamic inputs, until a given number of days or the first 6-hourly output
that is not finite, whichever comes first. A `FreeRunner` advances a model several days per jitted call (a chunk),
carrying its state from chunk to chunk: `TrainingCheckpointRunner` a demo-config training checkpoint, through terrax's
inference API; `PlusCheckpointRunner` a neuralgcm.plus training checkpoint, through plus's own API;
`ReleasedRunner` Google's released NeuralGCM, through neuralgcm's legacy API. Each gives at every
6-hourly output whether every field it observed is finite, and the maps of `FIELDS` it has.

A `PlusCheckpointRunner` made with a `flux_store`, of a plus model with a surface and top-of-atmosphere flux operator
(`FLUX_DATA_KEY`), also gives the maps of its 6-hour-mean fluxes, converted to the names and signs of `FLUX_FIELDS`
(`ace_fluxes`); they are outputs only, not checked for being finite.

`Diagnostics` reduces those maps to the run's time series, area-weighted global means of `SERIES_FIELDS`, of the
`FLUX_FIELDS` it has and of the 850 hPa zonal wind over `TRADE_WIND_BOX`, to monthly-mean maps of `MAP_FIELDS` and the
`FLUX_FIELDS` it has and, if asked, to daily-mean maps of fields it has. `era5_diagnostics` gives the same of ERA5
over the same times, to read the run's drift against, its fluxes from the ERA5 flux store the model trained on.
"""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import logging
import time
from typing import Any

import coordax
from flax import nnx
import jax
import jax.numpy as jnp
import neuralgcm
from neuralgcm.plus import model as plus_model
from neuralgcm.plus import train as plus_train
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import metrics
from ngcm_tools.scoring import plus_forecasts
from ngcm_tools.scoring import wandb_logging
import numpy as np
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import xarray_utils
from terrax.training import data_loading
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
# the observation operator of a plus model's surface and top-of-atmosphere fluxes, and the ERA5 6-hour-mean flux
# store's fields it predicts: W m-2, each the mean over the 6 h ending at its time, positive downward
FLUX_DATA_KEY = 'era5:surface_and_toa_fluxes'
ERA5_FLUX_VARIABLES = (
    'surface_solar_radiation_downwards',
    'surface_thermal_radiation_downwards',
    'surface_net_solar_radiation',
    'surface_net_thermal_radiation',
    'surface_latent_heat_flux',
    'surface_sensible_heat_flux',
    'top_net_solar_radiation',
    'top_net_thermal_radiation',
)
# the store's field that converts the TOA net solar radiation to upward; ERA5's, not predicted
TOA_INCIDENT_SOLAR = 'toa_incident_solar_radiation'
# ACE2-ERA5's names of the fluxes, each positive in the direction its name gives (upward for the latent and sensible
# heat fluxes), as sums of the ERA5 fields above: (added fields, subtracted fields). The flux-diagnostics demo models
# (`ngcm_tools.flux_diagnostics`, PR #69) predict these, and their free runs save them under these names.
_ACE_FROM_ERA5 = {
    'DSWRFsfc': (('surface_solar_radiation_downwards',), ()),
    'DLWRFsfc': (('surface_thermal_radiation_downwards',), ()),
    'USWRFsfc': (
        ('surface_solar_radiation_downwards',),
        ('surface_net_solar_radiation',),
    ),
    'ULWRFsfc': (
        ('surface_thermal_radiation_downwards',),
        ('surface_net_thermal_radiation',),
    ),
    'USWRFtoa': ((TOA_INCIDENT_SOLAR,), ('top_net_solar_radiation',)),
    'ULWRFtoa': ((), ('top_net_thermal_radiation',)),
    'LHTFLsfc': ((), ('surface_latent_heat_flux',)),
    'SHTFLsfc': ((), ('surface_sensible_heat_flux',)),
}
# the fluxes a run saves: each the mean over the 6 h ending at its output, in `FLUX_UNITS`, positive in the direction
# `FLUX_SIGN` gives
FLUX_FIELDS = tuple(_ACE_FROM_ERA5)
FLUX_UNITS = 'W m-2'
FLUX_SIGN = {
    name: 'positive downward' if name.startswith('D') else 'positive upward'
    for name in FLUX_FIELDS
}
DAY_DIM = 'day'
# the equatorial Pacific trade winds: 850 hPa zonal wind averaged over 5S-5N, 160-250E
TRADE_WIND_FIELD = 'u850'
TRADE_WIND_BOX = {'latitude': (-5.0, 5.0), 'longitude': (160.0, 250.0)}
TRADE_WIND_SERIES = 'u850_trade_wind_box'


def ace_fluxes(era5: Mapping[str, Any]) -> dict[str, Any]:
  """`FLUX_FIELDS` from ERA5's fluxes, positive downward, by their names in the ERA5 flux store: `ERA5_FLUX_VARIABLES`
  and `TOA_INCIDENT_SOLAR`, numpy arrays or xarray DataArrays alike."""
  fluxes = {}
  for name, (added, subtracted) in _ACE_FROM_ERA5.items():
    flux = 0
    for variable in added:
      flux = flux + era5[variable]
    for variable in subtracted:
      flux = flux - era5[variable]
    fluxes[name] = flux
  return fluxes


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
  """

  finite: np.ndarray
  maps: Mapping[str, np.ndarray]

  def __post_init__(self):
    for name, values in self.maps.items():
      if values.shape[0] != self.finite.shape[0]:
        raise ValueError(
            f'{name} has {values.shape[0]} outputs, the finite flags'
            f' {self.finite.shape[0]}'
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
    """Adds `chunk`'s outputs, at `times`; outputs that are not finite are left out of the monthly and daily means."""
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
      diagnostics.add(
          times[:kept],
          Chunk(
              chunk.finite[:kept],
              {name: values[:kept] for name, values in chunk.maps.items()},
          ),
      )
      hour = OUTPUT_HOURS * (done + kept)
      return SeedOutcome(seed, hours_run=hour, first_non_finite_hour=hour)
    diagnostics.add(times, chunk)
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


def _level_index(levels: np.ndarray, level: int) -> int:
  [index] = np.flatnonzero(np.isclose(np.asarray(levels), level))
  return int(index)


def _reduce_observation(
    observation,
    names: Sequence[str],
    levels: np.ndarray,
    flux_variables: Sequence[str] = (),
) -> dict[str, jax.Array]:
  """An output of a model observed by `forecasts.observation_queries`-like queries: `FINITE`, whether every field
  observed is finite, and the maps, (longitude, latitude), of the fields of `FIELDS` named `names`, pressure-level
  ones from `levels`, and of the fields `flux_variables` of its flux operator (`FLUX_DATA_KEY`), by their names there.
  The flux operator's fields do not count towards `FINITE`."""
  checked = {
      key: values for key, values in observation.items() if key != FLUX_DATA_KEY
  }
  leaves = [
      field.data for field in jax.tree.leaves(checked, is_leaf=coordax.is_field)
  ]
  outputs = {FINITE: _all_finite(leaves)}
  for variable in flux_variables:
    outputs[variable] = (
        observation[FLUX_DATA_KEY][variable]
        .order_as('longitude', 'latitude')
        .data
    )
  for name in names:
    field = FIELDS[name]
    if field.level is not None:
      values = observation['era5:pressure'][field.variable]
      values = values.order_as('pressure', 'longitude', 'latitude').data[
          _level_index(levels, field.level)
      ]
    else:
      operator = (
          'era5:precip'
          if field.variable == fields.PRECIPITATION
          else 'era5:surface'
      )
      values = (
          observation[operator][field.variable]
          .order_as('longitude', 'latitude')
          .data
      )
    outputs[name] = values
  return outputs


class TrainingCheckpointRunner(FreeRunner):
  """A demo-config model (`forecasts.model_from_training_checkpoint`) run through terrax's inference API.

  It assimilates the pressure-level ERA5 at the start and is observed every 6 h by its own ERA5 observation operators
  (`forecasts.observation_queries`), as scoring runs it, with ERA5's sea surface temperature and sea ice as dynamic
  inputs, NaN over land as the trainer reads them. Each chunk is one jitted scan of `advance` and `observe`.
  """

  def __init__(
      self,
      model: api.InferenceModel,
      data: forecasts.Era5,
      surface: xarray.Dataset,
  ):
    """`surface` is `sea_surface` over the whole run."""
    self._model = model
    self._data = data
    self._surface = surface
    substeps = _OUTPUT_INTERVAL / np.timedelta64(model.timestep)
    if substeps != int(substeps) or substeps < 1:
      raise ValueError(
          f'the model step {model.timestep} does not divide {OUTPUT_HOURS} h'
      )
    self._substeps = int(substeps)
    queries = forecasts.observation_queries()
    levels = coordinates.PressureLevels.with_era5_levels().centers

    def reduce(observation) -> dict[str, jax.Array]:
      return _reduce_observation(observation, self.names, levels)

    def unroll(model, state, dynamic_inputs, steps):
      def output_step(state, _):
        def substep(state, _):
          return model.advance(state, dynamic_inputs), None

        state, _ = jax.lax.scan(substep, state, length=self._substeps)
        observation = model.observe(state, queries, dynamic_inputs)
        return state, reduce(observation)

      return jax.lax.scan(output_step, state, length=steps)

    self._unroll = jax.jit(unroll, static_argnames='steps')

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(FIELDS)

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
    return state, Chunk(
        np.asarray(outputs.pop(FINITE)),
        {name: np.asarray(values) for name, values in outputs.items()},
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


def _plus_initial_state(model: plus_model.Model, inputs, forcings, rng):
  return model.initial_state(
      data_loading.sel_init_fields(inputs), forcings, rng
  )


def _plus_unroll(
    model: plus_model.Model,
    state,
    forcings,
    *,
    steps: int,
    steps_per_output: int,
    queries: Mapping[str, Mapping[str, coordax.Coordinate]],
    names: Sequence[str],
    levels: np.ndarray,
    flux_variables: Sequence[str],
):
  """`state` advanced `steps` outputs of `steps_per_output` model steps, and `_reduce_observation` of each."""

  def body(model, state, _):
    for _ in range(steps_per_output):
      state = model.step(state, forcings)
    observation = model.observe(state, queries, forcings)
    return state, _reduce_observation(
        observation, names, levels, flux_variables
    )

  return nnx.scan(body, in_axes=(None, nnx.Carry, 0), out_axes=(nnx.Carry, 0))(
      model, state, jnp.arange(steps)
  )


class PlusCheckpointRunner(FreeRunner):
  """A neuralgcm.plus model (`plus_forecasts.restore`) run through plus's own API, as the trainer's free run runs it
  (`neuralgcm.plus.free_run`): `Model.initial_state` from the data at the start, then `Model.step` to each output and
  `Model.observe` there, by the queries `TrainingCheckpointRunner` observes by (`forecasts.observation_queries`).

  Its inputs and its forcings, ERA5's sea surface temperature and sea ice, NaN over land, as the trainer reads them,
  are read a chunk at a time by terrax's data loader from the run's ERA5 stores, as the trainer's free run reads them;
  `plus_forecasts.restore` checks they are the scorer's (`forecasts.Era5`). Each chunk is one jitted scan.

  With a `flux_store`, it is also observed by its flux operator (`FLUX_DATA_KEY`) for `ERA5_FLUX_VARIABLES`, which its
  chunks hold as `FLUX_FIELDS` (`ace_fluxes`), with the store's TOA incident solar radiation at each output. They do
  not count towards `Chunk.finite`, so a run's survival is judged on the same fields with or without them; nor do they
  change the run, since observing does not change the model's state.
  """

  def __init__(
      self,
      model: plus_model.Model,
      datasets: Mapping[str, xarray.Dataset],
      queries: Mapping[str, Mapping[str, coordax.Coordinate]] | None = None,
      names: Sequence[str] = tuple(FIELDS),
      interval: np.timedelta64 = _OUTPUT_INTERVAL,
      flux_store: xarray.Dataset | None = None,
  ):
    """`datasets` are the run's opened ERA5 datasets. `queries` (default `forecasts.observation_queries()`), the
    fields of `FIELDS` read, `names`, and the interval between outputs, `interval`, differ from their defaults only in
    tests on small data. `flux_store` is the ERA5 6-hour-mean flux store (`open_flux_store`) on the grid of the
    queries, to observe the model's fluxes with.

    Raises:
      ValueError: `flux_store`, but the model has no flux operator, or the store is not on the queries' grid.
    """
    self._model = model
    self._datasets = dict(datasets)
    self._loader = plus_forecasts.data_loader(self._datasets)
    self._names = tuple(names)
    self._interval = interval
    self._flux_store = flux_store
    steps, remainder = divmod(interval, model.timestep)
    if remainder or steps < 1:
      raise ValueError(
          f'the model step {model.timestep} does not divide {interval}'
      )
    queries = (
        forecasts.observation_queries() if queries is None else dict(queries)
    )
    pressure = next(iter(queries['era5:pressure'].values()))
    levels = coordax.coords.extract(
        pressure, coordinates.PressureLevels
    ).centers
    flux_variables = ()
    if flux_store is not None:
      if FLUX_DATA_KEY not in model.operators:
        raise ValueError(
            f'the model has no {FLUX_DATA_KEY!r} operator to observe fluxes'
            f' by; its operators: {sorted(model.operators)}'
        )
      grid = coordax.coords.extract(pressure, coordinates.LonLatGrid)
      for dim in ('longitude', 'latitude'):
        if not np.allclose(
            flux_store[dim].values, grid.fields[dim].data, atol=1e-4
        ):
          raise ValueError(f"the flux store's {dim} is not the model's")
      flux_variables = ERA5_FLUX_VARIABLES
      queries[FLUX_DATA_KEY] = {variable: grid for variable in flux_variables}
    self._unroll_fn = functools.partial(
        _plus_unroll,
        steps_per_output=int(steps),
        queries=queries,
        names=self._names,
        levels=np.asarray(levels),
        flux_variables=flux_variables,
    )
    self._initial_state = nnx.jit(_plus_initial_state)
    # compiled unrolls, by number of outputs
    self._unrolls = {}

  @property
  def names(self) -> tuple[str, ...]:
    return self._names + (FLUX_FIELDS if self._flux_store is not None else ())

  def _sample(self, start: pd.Timestamp, steps: int):
    """The inputs at `start` and the forcings over the `steps` outputs from it, of one sample without a batch
    dimension, as the trainer's free run loads a chunk's."""
    timedelta = coordinates.TimeDelta(self._interval * np.arange(steps + 1))
    specs = plus_train.rollout_specs(
        timedelta,
        self._model.inputs_spec,
        self._model.forcings_spec,
        {},
        self._datasets,
    )
    end = start + pd.Timedelta(self._interval * steps)
    (sample,) = list(
        self._loader.build_eval_inputs(
            *specs,
            dataset_time_slice=(str(start), str(end)),
            batch_size_per_device=None,
            time_sample_offset=self._interval,
            batch_count=1,
        )
    )
    return sample

  def initialize(self, start: pd.Timestamp, seed: int) -> Any:
    inputs, forcings = self._sample(start, 1)
    return self._initial_state(
        self._model, inputs, forcings, coordax.field(jax.random.key(seed))
    )

  def advance(
      self, state: Any, chunk_start: pd.Timestamp, steps: int
  ) -> tuple[Any, Chunk]:
    if steps not in self._unrolls:
      self._unrolls[steps] = nnx.jit(
          functools.partial(self._unroll_fn, steps=steps)
      )
    _, forcings = self._sample(chunk_start, steps)
    state, outputs = self._unrolls[steps](self._model, state, forcings)
    outputs = jax.device_get(outputs)
    finite = np.asarray(outputs.pop(FINITE))
    maps = {name: np.asarray(outputs.pop(name)) for name in self._names}
    if self._flux_store is not None:
      times = pd.DatetimeIndex([
          chunk_start + pd.Timedelta(self._interval * (index + 1))
          for index in range(steps)
      ])
      era5 = {
          variable: np.asarray(outputs.pop(variable))
          for variable in ERA5_FLUX_VARIABLES
      }
      era5[TOA_INCIDENT_SOLAR] = (
          self._flux_store[TOA_INCIDENT_SOLAR]
          .sel(time=times)
          .transpose('time', 'longitude', 'latitude')
          .values
      )
      maps.update(ace_fluxes(era5))
    if outputs:
      raise ValueError(f'unexpected outputs {sorted(outputs)}')
    return state, Chunk(finite, maps)


def open_flux_store(path: str, data: forecasts.Era5) -> xarray.Dataset:
  """The ERA5 6-hour-mean flux store at `path` (its fields named as in `ERA5_FLUX_VARIABLES` and `TOA_INCIDENT_SOLAR`,
  positive downward), lazily.

  Raises:
    ValueError: the store is not on the grid of `data`.
  """
  store = xarray.open_zarr(path, chunks={})
  check_grid((store.longitude.values, store.latitude.values), data)
  return store


def era5_fluxes(store: xarray.Dataset) -> xarray.Dataset:
  """ERA5's `FLUX_FIELDS` from the flux store (`open_flux_store`), lazily, in float32, as the flux-diagnostics demo
  models were trained on them (`ngcm_tools.flux_diagnostics.open_flux_targets`, PR #69).
  """
  return xarray.Dataset({
      name: flux.astype(np.float32).assign_attrs(_attrs(name))
      for name, flux in ace_fluxes(store).items()
  })


def era5_chunk(
    data: forecasts.Era5,
    times: pd.DatetimeIndex,
    fluxes: xarray.Dataset | None = None,
) -> Chunk:
  """ERA5's maps of `FIELDS` at `times`, and of `FLUX_FIELDS` from `fluxes` (`era5_fluxes`) if given, as a chunk of a
  run."""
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
  """`Diagnostics` of ERA5 at the outputs of a run from `start` of `steps` outputs; with `fluxes` (`era5_fluxes`), of
  its `FLUX_FIELDS` too, and with `daily_fluxes` their daily-mean maps.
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


def check_grid(
    runner_grid: tuple[np.ndarray, np.ndarray], data: forecasts.Era5
) -> None:
  """Raises if a model's (longitude, latitude) are not ERA5's."""
  for values, dim in zip(runner_grid, ('longitude', 'latitude')):
    if not np.allclose(values, data.pressure[dim].values, atol=1e-4):
      raise ValueError(f"the model's {dim} is not ERA5's TL63 {dim}")


def training_runner(
    model: api.Model, data: forecasts.Era5, surface: xarray.Dataset
) -> TrainingCheckpointRunner:
  """A `TrainingCheckpointRunner` of `model`, whose observations are on ERA5's grid."""
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  return TrainingCheckpointRunner(
      api.InferenceModel.from_model_api(model), data, surface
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


def plus_runner(
    checkpoints_dir: str,
    step: int,
    data: forecasts.Era5,
    flux_store: str | None = None,
) -> tuple[PlusCheckpointRunner, plus_train.TrainConfig]:
  """A `PlusCheckpointRunner` of `step` of the plus training run whose `checkpoints` directory is `checkpoints_dir`,
  observed on ERA5's grid, and the run's config. With `flux_store`, the path of the ERA5 flux store the run's flux
  operator trained on, the runner also observes the model's fluxes.

  Raises:
    ValueError: `flux_store` is not the run's store of `FLUX_DATA_KEY`.
  """
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  config, model, datasets = plus_forecasts.restore(checkpoints_dir, step)
  store = None
  if flux_store is not None:
    trained_on = config.data.datasets.get(FLUX_DATA_KEY)
    if flux_store.rstrip('/') != (trained_on or '').rstrip('/'):
      raise ValueError(
          f'the flux store {flux_store} is not the one the run trained its'
          f' {FLUX_DATA_KEY!r} operator on, {trained_on}'
      )
    store = open_flux_store(flux_store, data)
  return PlusCheckpointRunner(model, datasets, flux_store=store), config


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
