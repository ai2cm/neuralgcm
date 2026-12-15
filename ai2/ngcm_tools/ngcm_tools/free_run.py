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

`Diagnostics` reduces those maps to the run's time series, area-weighted global means of `SERIES_FIELDS` and the
mean 850 hPa zonal wind over `TRADE_WIND_BOX`, and to monthly-mean maps of `MAP_FIELDS`. `era5_diagnostics` gives
the same of ERA5 over the same times, to read the run's drift against.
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
# the equatorial Pacific trade winds: 850 hPa zonal wind averaged over 5S-5N, 160-250E
TRADE_WIND_FIELD = 'u850'
TRADE_WIND_BOX = {'latitude': (-5.0, 5.0), 'longitude': (160.0, 250.0)}
TRADE_WIND_SERIES = 'u850_trade_wind_box'


@dataclasses.dataclass(frozen=True)
class Chunk:
  """A model's 6-hourly outputs over a chunk of a run.

  Attributes:
    finite: (steps,) whether every field the model observed at each output is finite.
    maps: each field's maps, (steps, longitude, latitude), by its name in `FIELDS`.
    full: if the runner gives them, every field it observed at each output, by its ERA5 variable name: pressure-level
      ones (steps, pressure, longitude, latitude), on ERA5's 37 levels, surface ones (steps, longitude, latitude);
      and its modal prognostics, by `MODAL_PREFIX` and their name: (steps, sigma, m, l) or (steps, m, l).
  """

  finite: np.ndarray
  maps: Mapping[str, np.ndarray]
  full: Mapping[str, np.ndarray] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    for name, values in {**self.maps, **self.full}.items():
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
  """A run's time series and monthly-mean maps, accumulated chunk by chunk."""

  def __init__(
      self,
      longitude: np.ndarray,
      latitude: np.ndarray,
      names: Sequence[str],
  ):
    """`names` are the fields of `FIELDS` the run has, on the grid of `longitude` and `latitude`."""
    unknown = set(names) - set(FIELDS)
    if unknown:
      raise ValueError(
          f'unknown fields {sorted(unknown)}; known: {list(FIELDS)}'
      )
    self.longitude = np.asarray(longitude)
    self.latitude = np.asarray(latitude)
    self.names = tuple(names)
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

  @property
  def _series_names(self) -> tuple[str, ...]:
    names = [name for name in SERIES_FIELDS if name in self.names]
    if TRADE_WIND_FIELD in self.names:
      names.append(TRADE_WIND_SERIES)
    return tuple(names)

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
    for month in months.unique():
      selected = np.asarray((months == month) & chunk.finite)
      if not selected.any():
        continue
      sums = self._sums.setdefault(
          month,
          {
              name: np.zeros((len(self.longitude), len(self.latitude)))
              for name in MAP_FIELDS
              if name in self.names
          },
      )
      for name in sums:
        sums[name] += chunk.maps[name][selected].sum(axis=0)
      self._counts[month] = self._counts.get(month, 0) + int(selected.sum())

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
    for name in SERIES_FIELDS:
      if name in dataset:
        dataset[name].attrs.update(
            units=FIELDS[name].units,
            long_name=f'area-weighted global mean {name}',
        )
    if TRADE_WIND_SERIES in dataset:
      dataset[TRADE_WIND_SERIES].attrs.update(
          units='m s-1',
          long_name='area-weighted mean 850 hPa zonal wind, 5S-5N, 160-250E',
      )
    return dataset

  def monthly_maps(self) -> xarray.Dataset:
    """The monthly mean maps of `MAP_FIELDS` over the finite outputs, with each month's count of them."""
    months = sorted(self._sums)
    coords = {
        MONTH_DIM: np.array(months, 'datetime64[ns]'),
        'longitude': self.longitude,
        'latitude': self.latitude,
    }
    names = [name for name in MAP_FIELDS if name in self.names]
    data = {}
    for name in names:
      values = (
          np.stack([
              self._sums[month][name] / self._counts[month] for month in months
          ])
          if months
          else np.zeros((0, len(self.longitude), len(self.latitude)))
      )
      data[name] = (
          (MONTH_DIM, 'longitude', 'latitude'),
          values.astype(np.float32),
          {'units': FIELDS[name].units},
      )
    data['n_outputs'] = (
        MONTH_DIM,
        np.array([self._counts[month] for month in months], int),
    )
    return xarray.Dataset(data, coords=coords)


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
      hour = OUTPUT_HOURS * (done + kept)
      return SeedOutcome(seed, hours_run=hour, first_non_finite_hour=hour)
    diagnostics.add(times, chunk)
    if recent is not None:
      recent.add(times, chunk)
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
  inputs, NaN over land as the trainer reads them. Each chunk is one jitted scan of `advance` and `observe`.
  """

  def __init__(
      self,
      model: api.InferenceModel,
      data: forecasts.Era5,
      surface: xarray.Dataset,
      full_outputs: bool = False,
  ):
    """`surface` is `sea_surface` over the whole run; with `full_outputs` its chunks hold `Chunk.full`."""
    self._model = model
    self._full_outputs = full_outputs
    self._data = data
    self._surface = surface
    substeps = _OUTPUT_INTERVAL / np.timedelta64(model.timestep)
    if substeps != int(substeps) or substeps < 1:
      raise ValueError(
          f'the model step {model.timestep} does not divide {OUTPUT_HOURS} h'
      )
    self._substeps = int(substeps)
    queries = forecasts.training_queries()
    levels = coordinates.PressureLevels.with_era5_levels().centers
    pressure_dims = ('pressure', 'longitude', 'latitude')
    surface_dims = ('longitude', 'latitude')

    def reduce(observation) -> dict[str, jax.Array]:
      leaves = [
          field.data
          for field in jax.tree.leaves(observation, is_leaf=coordax.is_field)
      ]
      outputs = {FINITE: _all_finite(leaves)}
      for name in self.names:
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
        return state, outputs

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
    full = outputs.pop(_FULL, {})
    return state, Chunk(
        np.asarray(outputs.pop(FINITE)),
        {name: np.asarray(values) for name, values in outputs.items()},
        {name: np.asarray(values) for name, values in full.items()},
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


def era5_chunk(data: forecasts.Era5, times: pd.DatetimeIndex) -> Chunk:
  """ERA5's maps of `FIELDS` at `times`, as a chunk of a run."""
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
  return Chunk(np.ones(len(times), bool), maps)


def era5_diagnostics(
    data: forecasts.Era5,
    start: pd.Timestamp,
    steps: int,
    chunk_steps: int,
) -> Diagnostics:
  """`Diagnostics` of ERA5 at the outputs of a run from `start` of `steps` outputs."""
  diagnostics = Diagnostics(
      data.pressure.longitude.values,
      data.pressure.latitude.values,
      tuple(FIELDS),
  )
  for done in range(0, steps, chunk_steps):
    count = min(chunk_steps, steps - done)
    times = output_times(start + pd.Timedelta(hours=OUTPUT_HOURS * done), count)
    diagnostics.add(times, era5_chunk(data, times))
  return diagnostics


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
) -> TrainingCheckpointRunner:
  """A `TrainingCheckpointRunner` of `model`, whose observations are on ERA5's grid."""
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  return TrainingCheckpointRunner(
      api.InferenceModel.from_model_api(model), data, surface, full_outputs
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
