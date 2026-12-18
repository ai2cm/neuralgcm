"""Free runs of an atmosphere model from ERA5, forced by ERA5's observed sea surface or with its own ocean, to test
its stability.

A run (`run_seed`) assimilates ERA5 at a start time and advances the model 6 h at a time, given ERA5's 6-hourly sea
surface temperature and sea ice as its dynamic inputs unless it predicts them, until a given number of days or the
first 6-hourly output that is not finite, whichever comes first. A `FreeRunner` advances a model several days per
jitted call (a chunk), carrying its state from chunk to chunk: `TrainingCheckpointRunner` a demo-config training
checkpoint, through terrax's inference API; `PlusCheckpointRunner` a neuralgcm.plus training checkpoint, through
plus's own API; `ReleasedRunner` Google's released NeuralGCM, through neuralgcm's legacy API; `CoupledV2Runner`
Google's released v2 coupled ocean-atmosphere NeuralGCM, through terrax's inference API, its ocean running freely.
Each gives at every 6-hourly output whether every field it observed is finite, and the maps of `FIELDS` it has. A
run's progress can be saved after each chunk and carried on from (`SeedCheckpoints`), so a stopped job resumes.

`Diagnostics` reduces those maps to the run's time series, area-weighted global means of `SERIES_FIELDS`, the
mean 850 hPa zonal wind over `TRADE_WIND_BOX` and, for a model with an ocean, each hemisphere's sea ice area and
extent, and to monthly-mean maps of `MAP_FIELDS`. `era5_diagnostics` gives the same of ERA5 over the same times, to
read the run's drift against.
"""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import logging
import pickle
import time
from typing import Any

import coordax
from etils import epath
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
from ngcm_tools.scoring import released_v2
from ngcm_tools.scoring import wandb_logging
import numpy as np
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import interpolators
from terrax.core import xarray_utils
from terrax.training import data_loading
import xarray

OUTPUT_HOURS = 6
_OUTPUT_INTERVAL = np.timedelta64(OUTPUT_HOURS, 'h')
TIME_DIM = 'time'
MONTH_DIM = 'month'
FINITE = 'finite'
# the fields a run is read by, by their logged names (`fields.Field.name`): the atmosphere's, which every model has
# (but the released v1 model, which has no 2 m temperature), and the ocean's, which only a coupled model predicts (a
# forced model's are ERA5's)
FIELDS = {
    field.name: field
    for field in (
        fields.Field(fields.TEMPERATURE, 850),
        fields.Field(fields.GEOPOTENTIAL, 500),
        fields.Field(fields.U_WIND, 850),
        fields.Field(fields.PRECIPITATION),
        fields.Field(fields.TEMPERATURE_2M),
        fields.Field(fields.SEA_SURFACE_TEMPERATURE),
        fields.Field(fields.SEA_ICE_COVER),
    )
}
OCEAN_FIELDS = ('sst', 'siconc')
ATMOSPHERE_FIELDS = tuple(name for name in FIELDS if name not in OCEAN_FIELDS)
# the fields whose area-weighted global mean is in the time series, where the model has them; sea surface temperature's
# is over the ocean (where it is finite)
SERIES_FIELDS = ('t850', 'z500', 'tp6h', 't2m', 'sst')
# the fields whose monthly-mean maps are written, where the model has them
MAP_FIELDS = ('t850', 'z500', 'u850', 'tp6h', 'sst', 'siconc')
# sea ice area (the area-weighted sum of sea ice cover) and extent (the area where the cover is at least
# `SEA_ICE_EXTENT_THRESHOLD`) of each hemisphere, from 'siconc', in 1e6 km2
SEA_ICE_FIELD = 'siconc'
SEA_ICE_SERIES = (
    'sea_ice_area_nh',
    'sea_ice_area_sh',
    'sea_ice_extent_nh',
    'sea_ice_extent_sh',
)
SEA_ICE_EXTENT_THRESHOLD = 0.15
_EARTH_RADIUS_KM = 6371.0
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
  """The mean of `values` over its longitude and latitude axes (`axes`, latitude last), weighted by the area of
  each latitude's band, as the scores are (`metrics.area_weights`)."""
  weights = metrics.area_weights(xarray.DataArray(latitude)).values
  longitude_axis, latitude_axis = axes
  shape = [1] * values.ndim
  shape[latitude_axis] = len(latitude)
  return (values * weights.reshape(shape)).mean(
      axis=(longitude_axis, latitude_axis)
  )


def ocean_mean(values: np.ndarray, latitude: np.ndarray) -> np.ndarray:
  """The mean of `values`, (time, longitude, latitude), over the points where it is finite, weighted by the area of
  each latitude's band, as `area_mean` is."""
  weights = metrics.area_weights(xarray.DataArray(latitude)).values
  weights = np.where(np.isfinite(values), weights[None, None, :], 0.0)
  return np.nansum(values * weights, axis=(1, 2)) / weights.sum(axis=(1, 2))


def cell_areas(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
  """The area of each grid cell, (longitude, latitude), in 1e6 km2: Earth's surface area shared out by the weights of
  `area_mean`, the area of each latitude's band."""
  weights = metrics.area_weights(xarray.DataArray(latitude)).values
  total = 4 * np.pi * _EARTH_RADIUS_KM**2 / 1e6
  return np.full(
      (len(longitude), len(latitude)),
      total * weights / (len(longitude) * weights.sum()),
  )


def sea_ice_series(
    cover: np.ndarray, longitude: np.ndarray, latitude: np.ndarray
) -> dict[str, np.ndarray]:
  """`SEA_ICE_SERIES` of sea ice cover `cover`, (time, longitude, latitude), NaN over land.

  Each ocean cell counts whole, coastal ones too: on TL63, whose coastal cells are partly land, the totals are well
  above observed ones (ERA5's Northern Hemisphere extent on 2016-01-01 is about 20e6 km2 here, against about 13.5e6
  observed). They compare a model with ERA5 on the same cells, not with other estimates.
  """
  areas = cell_areas(longitude, latitude)
  cover = np.nan_to_num(cover, nan=0.0)
  series = {}
  for hemisphere, in_hemisphere in (
      ('nh', latitude > 0),
      ('sh', latitude < 0),
  ):
    hemisphere_areas = areas * in_hemisphere[None, :]
    series[f'sea_ice_area_{hemisphere}'] = (cover * hemisphere_areas).sum(
        axis=(1, 2)
    )
    series[f'sea_ice_extent_{hemisphere}'] = (
        (cover >= SEA_ICE_EXTENT_THRESHOLD) * hemisphere_areas
    ).sum(axis=(1, 2))
  return series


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
    if SEA_ICE_FIELD in self.names:
      names.extend(SEA_ICE_SERIES)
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
    ice = (
        sea_ice_series(chunk.maps[SEA_ICE_FIELD], self.longitude, self.latitude)
        if SEA_ICE_FIELD in self.names
        else {}
    )
    for name in self._series_names:
      if name == TRADE_WIND_SERIES:
        values = self._trade_wind(chunk.maps[TRADE_WIND_FIELD])
      elif name in ice:
        values = ice[name]
      elif name in OCEAN_FIELDS:
        values = ocean_mean(chunk.maps[name], self.latitude)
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
    if 'sst' in dataset:
      dataset['sst'].attrs[
          'long_name'
      ] = 'area-weighted mean sea surface temperature over the ocean'
    if TRADE_WIND_SERIES in dataset:
      dataset[TRADE_WIND_SERIES].attrs.update(
          units='m s-1',
          long_name='area-weighted mean 850 hPa zonal wind, 5S-5N, 160-250E',
      )
    for name in SEA_ICE_SERIES:
      if name in dataset:
        quantity, _, hemisphere = name.removeprefix('sea_ice_').partition('_')
        dataset[name].attrs.update(
            units='1e6 km2',
            long_name=(
                f'sea ice {quantity}, {hemisphere.upper()}'
                + (
                    f' (cover >= {SEA_ICE_EXTENT_THRESHOLD})'
                    if quantity == 'extent'
                    else ''
                )
            ),
        )
    return dataset

  def state(self) -> dict[str, Any]:
    """What has been added so far, to resume from (`load_state`)."""
    return {
        'names': self.names,
        'times': list(self._times),
        'finite': list(self._finite),
        'series': {name: list(values) for name, values in self._series.items()},
        'sums': {month: dict(sums) for month, sums in self._sums.items()},
        'counts': dict(self._counts),
    }

  def load_state(self, state: Mapping[str, Any]) -> None:
    """Replaces what has been added with `state` (`state`), which must be of the same fields."""
    if tuple(state['names']) != self.names:
      raise ValueError(
          f'the saved diagnostics are of {state["names"]}, not {self.names}'
      )
    self._times = list(state['times'])
    self._finite = list(state['finite'])
    self._series = {
        name: list(values) for name, values in state['series'].items()
    }
    self._sums = {month: dict(sums) for month, sums in state['sums'].items()}
    self._counts = dict(state['counts'])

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


def output_times(chunk_start: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
  """The times of a chunk's outputs: every 6 h after `chunk_start`, `steps` of them."""
  return pd.date_range(
      chunk_start + pd.Timedelta(hours=OUTPUT_HOURS),
      periods=steps,
      freq=f'{OUTPUT_HOURS}h',
  )


def _is_key(leaf: Any) -> bool:
  return isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(
      leaf.dtype, jax.dtypes.prng_key
  )


def _state_to_saved(state: Any) -> list[Any]:
  """The leaves of `state`, jax arrays as host arrays and typed PRNG keys as their key data."""
  saved = []
  for leaf in jax.tree.leaves(state):
    if _is_key(leaf):
      leaf = jax.random.key_data(leaf)
    if isinstance(leaf, jax.Array):
      leaf = np.asarray(jax.device_get(leaf))
    saved.append(leaf)
  return saved


def _state_from_saved(template: Any, saved: Sequence[Any]) -> Any:
  """`template`'s tree with the leaves `saved` (`_state_to_saved`), its jax arrays' put on the device and checked
  against its own."""
  leaves, treedef = jax.tree.flatten(template)
  if len(leaves) != len(saved):
    raise ValueError(
        f'the saved state has {len(saved)} leaves, the model {len(leaves)}'
    )
  restored = []
  for leaf, value in zip(leaves, saved):
    if _is_key(leaf):
      value = jax.random.wrap_key_data(
          jnp.asarray(value), impl=jax.random.key_impl(leaf)
      )
    elif isinstance(leaf, jax.Array):
      if leaf.shape != np.shape(value):
        raise ValueError(
            f'a saved leaf of shape {np.shape(value)} is {leaf.shape} in the'
            ' model'
        )
      value = jnp.asarray(value, dtype=leaf.dtype)
    restored.append(value)
  return jax.tree.unflatten(treedef, restored)


@dataclasses.dataclass(frozen=True)
class SeedProgress:
  """How far a seed's run has got, saved after each chunk (`SeedCheckpoints`).

  Attributes:
    done: the 6-hourly outputs run.
    diagnostics: `Diagnostics.state` after them.
    state: the model's state after them (`_state_to_saved`), or None once the run has ended.
    outcome: the run's outcome once it has ended, else None.
  """

  done: int
  diagnostics: Mapping[str, Any]
  state: list[Any] | None
  outcome: SeedOutcome | None


class SeedCheckpoints:
  """Each seed's `SeedProgress`, pickled to `{directory}/seed{N}/progress.pkl`, so a run stopped (a preempted job)
  carries on from its last chunk when started again with the same `run_key`."""

  FILE = 'progress.pkl'

  def __init__(self, directory: str, run_key: Mapping[str, Any]):
    """`run_key` identifies the run (its model, start, length, chunks); progress saved under another key is refused
    rather than carried on from."""
    self._directory = directory.rstrip('/')
    self._run_key = dict(run_key)

  def path(self, seed: int) -> epath.Path:
    return epath.Path(f'{self._directory}/seed{seed}/{self.FILE}')

  def load(self, seed: int) -> SeedProgress | None:
    """The seed's saved progress, or None if there is none.

    Raises:
      ValueError: it was saved by another run.
    """
    path = self.path(seed)
    if not path.exists():
      return None
    saved = pickle.loads(path.read_bytes())
    if saved['run_key'] != self._run_key:
      raise ValueError(
          f'{path} was saved by another run, {saved["run_key"]}, not'
          f' {self._run_key}: give a new output directory, or delete it to'
          ' start again'
      )
    return saved['progress']

  def save(self, seed: int, progress: SeedProgress) -> None:
    """Saves the seed's progress, replacing what was saved (through a temporary file, so a stop mid-write leaves the
    last progress whole)."""
    path = self.path(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f'{self.FILE}.tmp'
    temporary.write_bytes(
        pickle.dumps({'run_key': self._run_key, 'progress': progress})
    )
    temporary.replace(path)


def run_seed(
    runner: FreeRunner,
    start: pd.Timestamp,
    seed: int,
    steps: int,
    chunk_steps: int,
    diagnostics: Diagnostics,
    on_chunk: Callable[[int, float], None] | None = None,
    checkpoints: SeedCheckpoints | None = None,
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
    checkpoints: where the run's progress is saved after each chunk and carried on from: a run that has ended is not
      run again, its diagnostics restored from it; one that has not continues from its last saved chunk, from the
      saved state, put into the tree of the state `runner.initialize` gives.

  Returns:
    How far the run got.
  """
  if steps < 1 or chunk_steps < 1:
    raise ValueError(
        f'steps and chunk_steps must be at least 1, got {steps}, {chunk_steps}'
    )
  progress = checkpoints.load(seed) if checkpoints is not None else None
  if progress is not None:
    diagnostics.load_state(progress.diagnostics)
    if progress.outcome is not None:
      logging.info('seed %d: ended before, %s', seed, progress.outcome)
      return progress.outcome
    logging.info(
        'seed %d: carrying on from %d h', seed, OUTPUT_HOURS * progress.done
    )
  state = runner.initialize(start, seed)
  done = 0
  if progress is not None:
    state = _state_from_saved(state, progress.state)
    done = progress.done

  def save(outcome: SeedOutcome | None) -> None:
    if checkpoints is not None:
      checkpoints.save(
          seed,
          SeedProgress(
              done,
              diagnostics.state(),
              None if outcome else _state_to_saved(state),
              outcome,
          ),
      )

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
      done += kept
      hour = OUTPUT_HOURS * done
      outcome = SeedOutcome(seed, hours_run=hour, first_non_finite_hour=hour)
      save(outcome)
      return outcome
    diagnostics.add(times, chunk)
    done += count
    save(None if done < steps else SeedOutcome(seed, OUTPUT_HOURS * done, None))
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
    observation, names: Sequence[str], levels: np.ndarray
) -> dict[str, jax.Array]:
  """An output of a model observed by `forecasts.observation_queries`-like queries: `FINITE`, whether every field
  observed is finite, and the maps, (longitude, latitude), of the fields of `FIELDS` named `names`, pressure-level
  ones from `levels`."""
  leaves = [
      field.data
      for field in jax.tree.leaves(observation, is_leaf=coordax.is_field)
  ]
  outputs = {FINITE: _all_finite(leaves)}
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


def _inference_unroll(
    model: api.InferenceModel,
    queries: Mapping[str, Mapping[str, coordax.Coordinate]],
    reduce: Callable[[Any], dict[str, jax.Array]],
):
  """A jitted unroll of `model` through terrax's inference API: `(model, state, dynamic_inputs, steps)` gives the
  state advanced `steps` outputs of 6 h and `reduce` of the observation by `queries` at each.
  """
  substeps = _OUTPUT_INTERVAL / np.timedelta64(model.timestep)
  if substeps != int(substeps) or substeps < 1:
    raise ValueError(
        f'the model step {model.timestep} does not divide {OUTPUT_HOURS} h'
    )

  def unroll(model, state, dynamic_inputs, steps):
    def output_step(state, _):
      def substep(state, _):
        return model.advance(state, dynamic_inputs), None

      state, _ = jax.lax.scan(substep, state, length=int(substeps))
      observation = model.observe(state, queries, dynamic_inputs)
      return state, reduce(observation)

    return jax.lax.scan(output_step, state, length=steps)

  return jax.jit(unroll, static_argnames='steps')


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
    levels = coordinates.PressureLevels.with_era5_levels().centers

    def reduce(observation) -> dict[str, jax.Array]:
      return _reduce_observation(observation, self.names, levels)

    self._unroll = _inference_unroll(
        model, forecasts.observation_queries(), reduce
    )

  @property
  def names(self) -> tuple[str, ...]:
    return ATMOSPHERE_FIELDS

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


@jax.tree_util.register_dataclass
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
    return tuple(name for name in ATMOSPHERE_FIELDS if name != 't2m')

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
):
  """`state` advanced `steps` outputs of `steps_per_output` model steps, and `_reduce_observation` of each."""

  def body(model, state, _):
    for _ in range(steps_per_output):
      state = model.step(state, forcings)
    observation = model.observe(state, queries, forcings)
    return state, _reduce_observation(observation, names, levels)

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
  """

  def __init__(
      self,
      model: plus_model.Model,
      datasets: Mapping[str, xarray.Dataset],
      queries: Mapping[str, Mapping[str, coordax.Coordinate]] | None = None,
      names: Sequence[str] = ATMOSPHERE_FIELDS,
      interval: np.timedelta64 = _OUTPUT_INTERVAL,
  ):
    """`datasets` are the run's opened ERA5 datasets. `queries` (default `forecasts.observation_queries()`), the
    fields of `FIELDS` read, `names`, and the interval between outputs, `interval`, differ from their defaults only in
    tests on small data."""
    self._model = model
    self._datasets = dict(datasets)
    self._loader = plus_forecasts.data_loader(self._datasets)
    self._names = tuple(names)
    self._interval = interval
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
    self._unroll_fn = functools.partial(
        _plus_unroll,
        steps_per_output=int(steps),
        queries=queries,
        names=self._names,
        levels=np.asarray(levels),
    )
    self._initial_state = nnx.jit(_plus_initial_state)
    # compiled unrolls, by number of outputs
    self._unrolls = {}

  @property
  def names(self) -> tuple[str, ...]:
    return self._names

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
    return state, Chunk(
        np.asarray(outputs.pop(FINITE)),
        {name: np.asarray(values) for name, values in outputs.items()},
    )


class CoupledV2Runner(FreeRunner):
  """Google's released v2 NeuralGCM (`released_v2.load_model`), a coupled ocean-atmosphere model, run through terrax's
  inference API without forcings: it assimilates ERA5 at the start (`released_v2.InitialConditions`), then its ocean
  runs freely. It is observed every 6 h by `released_v2.observation_queries`: its atmosphere on TL63 by its own
  operators, as `TrainingCheckpointRunner` observes our checkpoints, and its ocean on its own grid. Its ocean is NaN off
  its own ocean points (`model_ocean`), which are fewer than ERA5's; it is regridded conservatively to TL63 over them,
  and kept only on `ocean`, the TL63 points that are ERA5's ocean and have some of the model's. An output is finite if
  every field observed is, the ocean's on the model's ocean points. Each chunk is one jitted scan of `advance` and
  `observe`.
  """

  def __init__(
      self,
      model: api.InferenceModel,
      initial_conditions: Callable[[pd.Timestamp], xarray.Dataset],
      era5_ocean: np.ndarray,
  ):
    """`initial_conditions` gives the ERA5 it assimilates at a time (`released_v2.InitialConditions`); `era5_ocean`
    is ERA5's ocean points, (longitude, latitude) on TL63."""
    self._model = model
    self._initial_conditions = initial_conditions
    self._era5_ocean = np.asarray(era5_ocean, bool)
    self._queries = released_v2.observation_queries(ocean=True)
    self._levels = coordinates.PressureLevels.with_era5_levels().centers
    self._regrid = interpolators.ConservativeRegridder(
        coordinates.LonLatGrid.TL63(), skipna=True
    )
    # the model's ocean points, by start; and the unroll, built for those at the last start
    self._model_ocean: dict[pd.Timestamp, np.ndarray] = {}
    self._unroll = None
    self._unroll_start = None

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(FIELDS)

  def _to_tl63(self, values: jax.Array, model_ocean: np.ndarray) -> jax.Array:
    """`values`, (longitude, latitude) on the model's grid, regridded to TL63 over `model_ocean`."""
    on_ocean = coordax.field(
        jnp.where(model_ocean, values, jnp.nan), released_v2.model_grid()
    )
    return self._regrid(on_ocean).order_as('longitude', 'latitude').data

  def model_ocean(self, start: pd.Timestamp) -> np.ndarray:
    """The model's ocean points, (longitude, latitude) on its grid: where its sea surface temperature is finite once
    it has assimilated ERA5 at `start` (it keeps them NaN elsewhere, by its own land-sea mask).
    """
    if start not in self._model_ocean:
      initial = self._initial_conditions(start)
      state = self._model.assimilate(
          released_v2.model_inputs(self._model, initial),
          None,
          jax.random.key(0),
      )
      query = {
          released_v2.OCEAN_OPERATOR: {
              fields.SEA_SURFACE_TEMPERATURE: released_v2.model_grid()
          }
      }
      sst = self._model.observe(state, query, None)[released_v2.OCEAN_OPERATOR][
          fields.SEA_SURFACE_TEMPERATURE
      ]
      self._model_ocean[start] = np.isfinite(
          np.asarray(sst.order_as('longitude', 'latitude').data)
      )
    return self._model_ocean[start]

  def ocean(self, start: pd.Timestamp) -> np.ndarray:
    """The TL63 points its ocean is kept on, (longitude, latitude): ERA5's ocean points that hold some of the
    model's (`model_ocean` at `start`). Compare ERA5's ocean with it on these points.
    """
    model_ocean = self.model_ocean(start)
    covered = np.isfinite(
        np.asarray(self._to_tl63(jnp.ones(model_ocean.shape), model_ocean))
    )
    return self._era5_ocean & covered

  def _reduce(self, model_ocean: np.ndarray, ocean: np.ndarray):
    def reduce(observation) -> dict[str, jax.Array]:
      observation = dict(observation)
      model_fields = observation.pop(released_v2.OCEAN_OPERATOR)
      outputs = _reduce_observation(
          observation, ATMOSPHERE_FIELDS, self._levels
      )
      finite = outputs[FINITE]
      for name in OCEAN_FIELDS:
        values = (
            model_fields[FIELDS[name].variable]
            .order_as('longitude', 'latitude')
            .data
        )
        finite &= jnp.all(jnp.isfinite(values) | ~model_ocean)
        outputs[name] = jnp.where(
            ocean, self._to_tl63(values, model_ocean), jnp.nan
        )
      outputs[FINITE] = finite
      return outputs

    return reduce

  def initialize(self, start: pd.Timestamp, seed: int) -> Any:
    if self._unroll_start != start:
      self._unroll = _inference_unroll(
          self._model,
          self._queries,
          self._reduce(self.model_ocean(start), self.ocean(start)),
      )
      self._unroll_start = start
    return self._model.assimilate(
        released_v2.model_inputs(self._model, self._initial_conditions(start)),
        None,
        jax.random.key(seed),
    )

  def advance(
      self, state: Any, chunk_start: pd.Timestamp, steps: int
  ) -> tuple[Any, Chunk]:
    state, outputs = self._unroll(self._model, state, None, steps)
    outputs = jax.device_get(outputs)
    return state, Chunk(
        np.asarray(outputs.pop(FINITE)),
        {name: np.asarray(values) for name, values in outputs.items()},
    )


def era5_chunk(
    data: forecasts.Era5,
    times: pd.DatetimeIndex,
    names: Sequence[str] = tuple(FIELDS),
    ocean: np.ndarray | None = None,
) -> Chunk:
  """ERA5's maps of the fields of `FIELDS` named `names` at `times`, consecutive 6-hourly times, as a chunk of a
  run; its ocean's NaN off `ocean`, (longitude, latitude), if given."""
  maps = {}
  window = slice(times[0], times[-1])
  for name in names:
    field = FIELDS[name]
    store = {
        fields.PRECIPITATION: data.precipitation,
        fields.TEMPERATURE_2M: data.surface,
        fields.SEA_SURFACE_TEMPERATURE: data.surface,
        fields.SEA_ICE_COVER: data.surface,
    }.get(field.variable, data.pressure)
    # a slice, not the list of times, so each store chunk is read once
    values = store[field.variable].sel(time=window)
    if field.level is not None:
      values = values.sel(level=field.level)
    if values.sizes['time'] != len(times):
      raise ValueError(
          f'ERA5 has {values.sizes["time"]} times of {name} from {times[0]}'
          f' to {times[-1]}, not {len(times)}'
      )
    maps[name] = values.transpose('time', 'longitude', 'latitude').values
    if ocean is not None and name in OCEAN_FIELDS:
      maps[name] = np.where(ocean[None], maps[name], np.nan)
  return Chunk(np.ones(len(times), bool), maps)


def era5_diagnostics(
    data: forecasts.Era5,
    start: pd.Timestamp,
    steps: int,
    chunk_steps: int,
    names: Sequence[str] = tuple(FIELDS),
    ocean: np.ndarray | None = None,
) -> Diagnostics:
  """`Diagnostics` of ERA5's fields named `names` at the outputs of a run from `start` of `steps` outputs, its ocean's
  on `ocean` (`era5_chunk`)."""
  diagnostics = Diagnostics(
      data.pressure.longitude.values,
      data.pressure.latitude.values,
      names,
  )
  for done in range(0, steps, chunk_steps):
    count = min(chunk_steps, steps - done)
    times = output_times(start + pd.Timedelta(hours=OUTPUT_HOURS * done), count)
    diagnostics.add(times, era5_chunk(data, times, names, ocean))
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
    checkpoints_dir: str, step: int, data: forecasts.Era5
) -> tuple[PlusCheckpointRunner, plus_train.TrainConfig]:
  """A `PlusCheckpointRunner` of `step` of the plus training run whose `checkpoints` directory is `checkpoints_dir`,
  observed on ERA5's grid, and the run's config."""
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  config, model, datasets = plus_forecasts.restore(checkpoints_dir, step)
  return PlusCheckpointRunner(model, datasets), config


def era5_ocean(data: forecasts.Era5, time: pd.Timestamp) -> np.ndarray:
  """ERA5's ocean points on TL63, (longitude, latitude): where its sea surface temperature at `time` is finite (the
  same points at every time)."""
  return np.isfinite(
      data.surface[fields.SEA_SURFACE_TEMPERATURE]
      .sel(time=time)
      .transpose('longitude', 'latitude')
      .values
  )


def v2_runner(
    model: api.InferenceModel,
    data: forecasts.Era5,
    initial_conditions: Callable[[pd.Timestamp], xarray.Dataset],
    start: pd.Timestamp,
) -> CoupledV2Runner:
  """A `CoupledV2Runner` of `model`, observed on ERA5's grid, with ERA5's ocean points at `start`."""
  grid = coordinates.LonLatGrid.TL63()
  check_grid(
      (grid.fields['longitude'].data, grid.fields['latitude'].data), data
  )
  return CoupledV2Runner(model, initial_conditions, era5_ocean(data, start))


def log_seed_progress(seed: int) -> Callable[[int, float], None]:
  """An `on_chunk` for `run_seed` that logs each chunk's wall time per 6-hourly output."""
  outputs_so_far = [0]

  def on_chunk(count: int, seconds: float) -> None:
    outputs_so_far[0] += count
    logging.info(
        'seed %d: %d h run in this job; this chunk %d outputs in %.1f s, %.3f'
        ' s per 6 h, %.2f s per simulated day',
        seed,
        OUTPUT_HOURS * outputs_so_far[0],
        count,
        seconds,
        seconds / count,
        seconds / count * 24 / OUTPUT_HOURS,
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
