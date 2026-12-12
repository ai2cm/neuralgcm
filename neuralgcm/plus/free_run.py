"""Year-long free runs of a model during training, and their climate statistics.

A free run initializes an ensemble of model states from data at a start time
and steps them forward, given only forcings (dynamic inputs such as sea
surface temperature and sea ice), for a fixed duration. It is observed at
evenly spaced outputs, every 6 hours by default. It is the inline analogue of
the offline one-year stability test of `ai2/ngcm_tools/ngcm_tools/free_run.py`
(`ai2/scripts/atmosphere/free_run.py`), and its statistics follow that test's
definitions, so that the two are comparable:

* An output is finite if every field observed at it is finite. A member's
  days finite are the days from the start to its last output before the
  first that is not finite: `n * interval / 1 day`, with `n` the number of
  outputs before it, all outputs if every one is finite. The offline test
  computes `(first_non_finite_hour - 6) / 24`, or `hours_run / 24`.
* Global means are means over longitude and latitude weighted by cos(latitude)
  normalized to mean 1 over the latitudes (`area_mean`), as the offline
  test's `area_mean` weights them.
* The trade-wind index is the same mean of 850 hPa zonal wind over 5S-5N,
  160-250E (`TRADE_WIND_BOX`, edges included), weights normalized over the
  latitudes of the box.
* Quarters are the calendar quarters of output times, starting with the
  quarter of the first output, as `pandas.resample('QS')` bins the offline
  test's time series, and only the first four are kept, as the report's
  figures keep them (`resample(time='QS').mean().values[:4]`). For a run of
  366 days from 2020-01-01T00 they are the quarters of 2020, and the last
  output, 2021-01-01T00, is in none.

The run steps through the duration in chunks, each one jitted scan, loading
only the forcings of the chunk. Statistics are accumulated on device as
running sums, of anomalies from the reference statistics so that float32 sums
over a year keep their precision. Chunks stop once every member has gone
non-finite.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import logging
import math
import re

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import model as model_lib
import numpy as np
import pandas as pd
from terrax.core import coordinates
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.training import data_loading
from terrax.training import train_utils
import xarray

Datasets = dict[str, dict[str, cx.Field]]
# Returns the inputs, or None after the first chunk, and the forcings of the
# chunk of `count` outputs from output `first`, see `FreeRun`.
ChunkData = Callable[[int, int], tuple[Datasets | None, Datasets]]

# The equatorial Pacific trade winds, as the offline test's `TRADE_WIND_BOX`.
TRADE_WIND_BOX = {'latitude': (-5.0, 5.0), 'longitude': (160.0, 250.0)}
TRADE_WIND = 'trade_wind'
# The quarters kept, as the report's figures keep them.
MAX_QUARTERS = 4
_DAY = np.timedelta64(1, 'D')


@dataclasses.dataclass(frozen=True)
class MapField:
  """A map of a variable at a pressure level, such as 850 hPa temperature.

  Attributes:
    data_key: Key of the dataset and of the observation.
    variable: Name of the variable.
    level: Pressure level, in the units of the dataset's levels (hPa).
  """

  data_key: str
  variable: str
  level: float


@dataclasses.dataclass(frozen=True)
class Statistics:
  """The statistics of a free run, of maps on one longitude-latitude grid.

  Attributes:
    fields: Maps, by short name such as 't850'.
    drift: Names of fields whose global mean drift from the reference is
      averaged by quarter.
    time_mean_rmse: Names of fields whose full-period time-mean map is scored
      by RMSE against the reference's.
    trade_wind: Name of the field of 850 hPa zonal wind whose trade-wind
      index is averaged by quarter, if any.
    longitude: Longitudes of the grid, in degrees.
    latitude: Latitudes of the grid, in degrees.
  """

  fields: Mapping[str, MapField]
  drift: tuple[str, ...]
  time_mean_rmse: tuple[str, ...]
  trade_wind: str | None
  longitude: np.ndarray
  latitude: np.ndarray

  def __post_init__(self):
    used = [*self.drift, *self.time_mean_rmse]
    if self.trade_wind is not None:
      used.append(self.trade_wind)
    if missing := sorted(set(used) - set(self.fields)):
      raise ValueError(f'Statistics of unknown fields {missing}.')
    lon, lat = self.box_masks()
    if not lon.any() or not lat.any():
      raise ValueError('The grid has no points in the trade-wind box.')

  @property
  def series(self) -> tuple[str, ...]:
    """Names of the series averaged by quarter: drift fields and trade wind."""
    names = tuple(self.drift)
    if self.trade_wind is not None:
      names += (TRADE_WIND,)
    return names

  def weights(self) -> np.ndarray:
    return area_weights(self.latitude)

  def box_masks(self) -> tuple[np.ndarray, np.ndarray]:
    """Returns masks of the longitudes and latitudes in `TRADE_WIND_BOX`."""
    return (
        _in(self.longitude, TRADE_WIND_BOX['longitude']),
        _in(self.latitude, TRADE_WIND_BOX['latitude']),
    )

  def series_values(self, maps: Mapping[str, jax.Array]) -> dict[str, object]:
    """Returns the values of `series` of maps, by series.

    Args:
      maps: Maps with trailing longitude and latitude axes, by field name.
    """
    values = {}
    for name in self.drift:
      values[name] = area_mean(maps[name], self.weights())
    if self.trade_wind is not None:
      lon, lat = self.box_masks()
      box = maps[self.trade_wind][..., lon, :][..., lat]
      values[TRADE_WIND] = area_mean(box, area_weights(self.latitude[lat]))
    return values


def _in(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
  low, high = bounds
  return (values >= low) & (values <= high)


def area_weights(latitude: np.ndarray) -> np.ndarray:
  """Returns cos(latitude), normalized to mean 1 over `latitude` (degrees)."""
  weights = np.cos(np.deg2rad(np.asarray(latitude, np.float64)))
  return weights / weights.mean()


def area_mean(values, weights: np.ndarray):
  """Returns the mean of `values` over its trailing longitude and latitude axes.

  Args:
    values: Numpy or jax values with trailing longitude and latitude axes.
    weights: Weights of latitudes, of mean 1, see `area_weights`.
  """
  return (values * weights).mean(axis=(-2, -1))


@dataclasses.dataclass(frozen=True)
class Schedule:
  """The outputs of a free run, and its chunks.

  Attributes:
    start: Initial time.
    interval: Interval between outputs, the first one `interval` after
      `start`.
    outputs: Number of outputs.
    chunk_outputs: Number of outputs of each chunk but the last, which may
      have fewer.
  """

  start: np.datetime64
  interval: np.timedelta64
  outputs: int
  chunk_outputs: int

  def __post_init__(self):
    if self.outputs < 1 or self.chunk_outputs < 1:
      raise ValueError('A free run needs at least one output in each chunk.')

  def times(self) -> np.ndarray:
    """Returns the times of the outputs."""
    return self.start + self.interval * np.arange(1, self.outputs + 1)

  def chunks(self) -> list[tuple[int, int]]:
    """Returns the index of the first output and the count of each chunk."""
    return [
        (first, min(self.chunk_outputs, self.outputs - first))
        for first in range(0, self.outputs, self.chunk_outputs)
    ]

  def quarters(self) -> np.ndarray:
    """Returns the quarter of each output, `quarter_count()` if in none kept.

    Quarters are calendar quarters from that of the first output.
    """
    periods = pd.DatetimeIndex(self.times()).to_period('Q')
    labels = np.array([(p - periods[0]).n for p in periods], np.int32)
    return np.minimum(labels, self.quarter_count())

  def quarter_count(self) -> int:
    """Returns the number of quarters kept, at most `MAX_QUARTERS`."""
    periods = pd.DatetimeIndex(self.times()[[0, -1]]).to_period('Q')
    return min(MAX_QUARTERS, (periods[1] - periods[0]).n + 1)

  def quarter_ends(self) -> np.ndarray:
    """Returns the number of outputs up to the end of each quarter kept."""
    quarters = self.quarters()
    return np.array([
        np.flatnonzero(quarters == q)[-1] + 1
        for q in range(self.quarter_count())
    ])


@dataclasses.dataclass(frozen=True)
class Reference:
  """Statistics of reference data, such as ERA5, at the outputs of a run.

  Attributes:
    quarter_means: Mean of each series of `Statistics.series` over the
      outputs of each quarter kept, by series.
    time_means: Mean map over all outputs of each field of
      `Statistics.time_mean_rmse`, by field, of shape (longitude, latitude).
  """

  quarter_means: dict[str, np.ndarray]
  time_means: dict[str, np.ndarray]


def _level_index(levels: np.ndarray, level: float) -> int:
  matches = np.flatnonzero(np.isclose(np.asarray(levels, np.float64), level))
  if len(matches) != 1:
    raise ValueError(f'Level {level} is not one of the levels {levels}.')
  return int(matches[0])


def _dataset_map(dataset: xarray.Dataset, field: MapField) -> xarray.DataArray:
  """Returns `field` in `dataset`, with dimensions time, longitude, latitude."""
  values = dataset[field.variable]
  (vertical,) = [
      d for d in values.dims if d not in ('time', 'longitude', 'latitude')
  ]
  index = _level_index(values[vertical].values, field.level)
  return values.isel({vertical: index}).transpose(
      'time', 'longitude', 'latitude'
  )


def reference_statistics(
    datasets: Mapping[str, xarray.Dataset],
    statistics: Statistics,
    schedule: Schedule,
) -> Reference:
  """Returns the statistics of `datasets` at the outputs of `schedule`.

  The data is read a chunk of outputs at a time, and summed in float64.
  """
  times = schedule.times()
  quarters = schedule.quarters()
  count = schedule.quarter_count()
  needed = set(statistics.series) | set(statistics.time_mean_rmse)
  if TRADE_WIND in needed:
    needed = (needed - {TRADE_WIND}) | {statistics.trade_wind}
  fields = {name: statistics.fields[name] for name in sorted(needed)}
  series_sums = {name: np.zeros(count) for name in statistics.series}
  map_sums = {
      name: np.zeros((len(statistics.longitude), len(statistics.latitude)))
      for name in statistics.time_mean_rmse
  }
  for first, chunk_count in schedule.chunks():
    chunk_times = times[first : first + chunk_count]
    maps = {
        name: (
            _dataset_map(datasets[f.data_key], f)
            .sel(time=chunk_times)
            .values.astype(np.float64)
        )
        for name, f in fields.items()
    }
    for name, values in statistics.series_values(maps).items():
      for q in range(count):
        selected = quarters[first : first + chunk_count] == q
        series_sums[name][q] += values[selected].sum()
    for name in statistics.time_mean_rmse:
      map_sums[name] += maps[name].sum(axis=0)
  counts = np.array([(quarters == q).sum() for q in range(count)])
  return Reference(
      quarter_means={k: v / counts for k, v in series_sums.items()},
      time_means={k: v / len(times) for k, v in map_sums.items()},
  )


def zeros_accumulator(
    member_shape: tuple[int, ...], statistics: Statistics, quarters: int
) -> dict[str, object]:
  """Returns the running sums of a run before its first output.

  Sums are over the outputs at which a member is still finite:

  * `alive`: whether every output of a member so far is finite.
  * `finite_outputs`: number of outputs before a member's first that is not
    finite.
  * `series`: sums, by quarter, of each series minus its reference quarter
    mean, by series, of shape (quarters + 1, *members). The last row sums
    outputs in no quarter kept.
  * `maps`: sums of each field of `Statistics.time_mean_rmse` minus its
    reference time mean, of shape (*members, longitude, latitude).
  """
  grid = (len(statistics.longitude), len(statistics.latitude))
  return {
      'alive': jnp.ones(member_shape, bool),
      'finite_outputs': jnp.zeros(member_shape, jnp.int32),
      'series': {
          name: jnp.zeros((quarters + 1, *member_shape), jnp.float32)
          for name in statistics.series
      },
      'maps': {
          name: jnp.zeros((*member_shape, *grid), jnp.float32)
          for name in statistics.time_mean_rmse
      },
  }


def device_reference(reference: Reference) -> dict[str, dict[str, jax.Array]]:
  """Returns `reference` as float32 arrays, quarter means padded with a zero."""
  return {
      'series': {
          k: jnp.asarray(np.append(v, 0.0), jnp.float32)
          for k, v in reference.quarter_means.items()
      },
      'maps': {
          k: jnp.asarray(v, jnp.float32)
          for k, v in reference.time_means.items()
      },
  }


def accumulate(
    accumulator: dict[str, object],
    finite: jax.Array,
    maps: Mapping[str, jax.Array],
    quarter: jax.Array,
    reference: dict[str, dict[str, jax.Array]],
    statistics: Statistics,
) -> dict[str, object]:
  """Returns `accumulator` with the output of a run added, see `zeros_accumulator`.

  Args:
    accumulator: Sums of the outputs so far.
    finite: Whether each member's output is finite, of shape (*members).
    maps: Maps of the output, by field, of shape (*members, longitude,
      latitude).
    quarter: Index of the output's quarter, `schedule.quarter_count()` if in none kept.
    reference: Reference statistics, see `device_reference`.
    statistics: The statistics.
  """
  alive = accumulator['alive'] & finite
  series = dict(accumulator['series'])
  for name, values in statistics.series_values(maps).items():
    anomaly = values - reference['series'][name][quarter]
    series[name] = series[name].at[quarter].add(jnp.where(alive, anomaly, 0.0))
  sums = dict(accumulator['maps'])
  for name in statistics.time_mean_rmse:
    anomaly = maps[name] - reference['maps'][name]
    sums[name] = sums[name] + jnp.where(alive[..., None, None], anomaly, 0.0)
  return {
      'alive': alive,
      'finite_outputs': accumulator['finite_outputs'] + alive.astype(jnp.int32),
      'series': series,
      'maps': sums,
  }


def _member_values(values: np.ndarray, members: int) -> np.ndarray:
  """Returns the first `members` members, from the trailing member axes."""
  return values.reshape(*values.shape[: values.ndim - 2], -1)[..., :members]


def metric_values(
    name: str,
    accumulator: Mapping[str, object],
    members: int,
    reference: Reference,
    schedule: Schedule,
    statistics: Statistics,
) -> dict[str, float]:
  """Returns the metrics of a free run, keyed `{name}.{metric}`.

  Members are those of the trailing (batch, ensemble) axes of the
  accumulator, flattened, of which the first `members` are scored. A member is
  finite over a quarter, or over the run, if every one of its outputs up to
  the end of it is finite. Values over members with none finite are NaN.

  * `days_finite/member{i}`: days finite of member i, see the module
    docstring; `days_finite_min` their minimum.
  * `members_finite`: number of members finite over the run.
  * `{field}_drift_q{k}`: for each field of `Statistics.drift`, the mean over
    the outputs of quarter k (from 1) of its global mean minus the
    reference's, averaged over members finite over the quarter; with `_min`
    and `_max` over those members.
  * `time_mean_rmse/{field}`: for each field of `Statistics.time_mean_rmse`,
    the root of the area-weighted mean over the grid of the squared
    difference between a member's mean map over all outputs and the
    reference's, averaged over members finite over the run.
  * `trade_wind_q{k}`: the trade-wind index over quarter k, averaged over
    members finite over the quarter, and `trade_wind_q{k}_era5` the
    reference's.

  Args:
    name: Name of the evaluation.
    accumulator: Sums of the run, as numpy arrays, see `zeros_accumulator`.
    members: Number of members scored.
    reference: Reference statistics.
    schedule: Outputs of the run.
    statistics: The statistics.
  """
  finite_outputs = _member_values(
      np.asarray(accumulator['finite_outputs']), members
  )
  days = finite_outputs * (schedule.interval / _DAY)
  values = {
      f'{name}.days_finite/member{i}': float(d) for i, d in enumerate(days)
  }
  values[f'{name}.days_finite_min'] = float(days.min())
  full = finite_outputs == schedule.outputs
  values[f'{name}.members_finite'] = float(full.sum())

  quarter_counts = np.bincount(
      schedule.quarters(), minlength=schedule.quarter_count() + 1
  )
  for q, end in enumerate(schedule.quarter_ends()):
    valid = finite_outputs >= end
    for series in statistics.series:
      sums = _member_values(np.asarray(accumulator['series'][series]), members)
      anomaly = sums[q][valid] / quarter_counts[q]
      reference_mean = reference.quarter_means[series][q]
      if series == TRADE_WIND:
        key = f'{name}.{TRADE_WIND}_q{q + 1}'
        values[key] = _mean(anomaly + reference_mean)
        values[f'{key}_era5'] = float(reference_mean)
      else:
        key = f'{name}.{series}_drift_q{q + 1}'
        values[key] = _mean(anomaly)
        values[f'{key}_min'] = _reduce(np.min, anomaly)
        values[f'{key}_max'] = _reduce(np.max, anomaly)

  weights = statistics.weights()
  for field in statistics.time_mean_rmse:
    sums = np.asarray(accumulator['maps'][field], np.float64)
    sums = sums.reshape(-1, *sums.shape[-2:])[:members][full]
    mean_anomaly = sums / schedule.outputs
    rmse = np.sqrt(area_mean(mean_anomaly**2, weights))
    values[f'{name}.time_mean_rmse/{field}'] = _mean(rmse)
  return values


def _mean(values: np.ndarray) -> float:
  return float(values.mean()) if values.size else math.nan


def _reduce(fn, values: np.ndarray) -> float:
  return float(fn(values)) if values.size else math.nan


def _members_finite(observation, member_dims: tuple[str, ...]) -> jax.Array:
  """Returns whether every observed field of each member is finite."""
  finite = []
  for field in jax.tree.leaves(observation, is_leaf=cx.is_field):
    if not jnp.issubdtype(field.dtype, jnp.floating):
      continue
    data = field.order_as(*member_dims, ...).data
    shape = data.shape[: len(member_dims)]
    finite.append(jnp.isfinite(data.reshape(*shape, -1)).all(axis=-1))
  return functools.reduce(jnp.logical_and, finite)


# Ops that exchange data between devices, as named in compiled HLO.
_COLLECTIVES = (
    'all-gather',
    'all-reduce',
    'all-to-all',
    'collective-permute',
    'reduce-scatter',
    'collective-broadcast',
)
_COLLECTIVE_OP = re.compile(r'\s(' + '|'.join(_COLLECTIVES) + r')(-start)?\(')


def collective_counts(hlo_text: str) -> dict[str, int]:
  """Returns the number of each collective op in compiled HLO text."""
  return {
      op: len(re.findall(rf'\s{op}(-start)?\(', hlo_text))
      for op in _COLLECTIVES
  }


def collective_sources(hlo_text: str, limit: int = 10) -> list[str]:
  """Returns where up to `limit` collectives of compiled HLO text come from.

  Each is the op, with the jax operation and source line of its metadata.
  """
  sources = []
  for line in hlo_text.splitlines():
    if not (match := _COLLECTIVE_OP.search(line)):
      continue
    op_name = re.search(r'op_name="([^"]*)"', line)
    source_file = re.search(r'source_file="([^"]*)"', line)
    source_line = re.search(r'source_line=(\d+)', line)
    where = op_name.group(1) if op_name else 'no op_name'
    if source_file:
      where += f' at {source_file.group(1)}'
      if source_line:
        where += f':{source_line.group(1)}'
    sources.append(f'{match.group(1)}: {where}')
    if len(sources) == limit:
      break
  return sources


def _member_spec(coord: cx.Coordinate) -> jax.sharding.PartitionSpec:
  """Returns the sharding of a field's batch and ensemble dimensions."""
  return jax.sharding.PartitionSpec(
      *[dim if dim in ('batch', 'ensemble') else None for dim in coord.dims]
  )


def _resized(coord: cx.Coordinate, axes: Mapping[str, cx.Coordinate]):
  """Returns `coord` with its axes of the dimensions of `axes` replaced."""
  parts = (
      coord.coordinates if isinstance(coord, cx.CartesianProduct) else (coord,)
  )
  return cx.coords.compose(*[
      axes.get(part.dims[0], part) if part.ndim == 1 else part for part in parts
  ])


def _split_fields(tree):
  """Returns the structure, coordinates and arrays of a tree of fields.

  shard_map splits arrays, not fields, whose coordinates hold their sizes.
  """
  fields, treedef = jax.tree.flatten(tree, is_leaf=cx.is_field)
  for field in fields:
    if not cx.is_field(field):
      raise ValueError(f'A state of a free run has a non-field leaf: {field}')
  return treedef, [f.coordinate for f in fields], [f.data for f in fields]


def _join_fields(treedef, coords, arrays):
  """Returns the tree of fields of `_split_fields`."""
  return jax.tree.unflatten(
      treedef, [cx.field(a, c) for a, c in zip(arrays, coords)]
  )


@dataclasses.dataclass
class FreeRun:
  """Free runs of a model's ensemble, sharded over the batch and ensemble axes.

  The members are rollouts from the same initial condition, laid out on
  `batch` and `ensemble` axes, as training lays out samples and their
  ensembles: the batch axis holds copies of the initial condition, as many
  as needed for `members` members, rounded up to fill every device of the
  mesh's batch axis. Member i is at batch i // ensemble size and ensemble
  member i % ensemble size; members past `members` are run, since their
  devices are there anyway, but not scored. Every member has its own key,
  from `seed`.

  Members never exchange data, so each device runs its own members, under
  `jax.shard_map` over the batch and ensemble axes, as a program of one
  device: the model, its parameters, the data of one sample and the
  reference statistics are replicated, and the states, keys and running sums
  of the members are split between devices. On 8 GPUs, leaving the layout to
  XLA's sharding propagation gave a chunk all-gathers within its loop, in
  which the run deadlocked; constraining the shardings did not remove them.
  Each chunk length is compiled ahead of time and its program checked: one
  with a collective raises rather than risking a deadlock. Fields cannot be
  sharded spatially (over the z, x or y axes) in a free run.

  Attributes:
    model: The model, whose parameters are replaced by those given to `run`,
      and whose other state, such as normalization statistics, is used.
    unsharded_model: The same model built without a mesh, which runs the
      members of each device: a model built with the mesh constrains its
      fields' sharding, which shard_map does not allow.
    mesh: Mesh sharding the rollouts.
    ensemble_size: Size of the ensemble axis.
    batch_size: Size of the batch axis, over all devices.
    members: Number of members scored.
    seed: Seed of the keys of the members.
    queries: Queries observed at each output, whose fields are checked to be
      finite. They include the maps of `statistics`.
    statistics: The statistics of the run.
    schedule: The outputs of the run.
    reference: Reference statistics.
    chunk_data: Returns the inputs, for the first chunk, and the forcings of
      a chunk, of one sample without a batch dimension: they are copied to
      the `batch_size` members on device.
    matmul_precision: jax's default precision of float32 matrix products in
      the run, see `jax.default_matmul_precision`, or unset to keep the
      process's. The offline test runs at 'highest'.
  """

  model: model_lib.Model
  unsharded_model: model_lib.Model
  mesh: parallelism.Mesh
  ensemble_size: int
  batch_size: int
  members: int
  seed: int
  queries: Mapping[str, Mapping[str, cx.Coordinate]]
  statistics: Statistics
  schedule: Schedule
  reference: Reference
  chunk_data: ChunkData
  matmul_precision: str | None = 'highest'

  def __post_init__(self):
    if self.members > self.batch_size * self.ensemble_size:
      raise ValueError(
          f'{self.members} members need more than {self.batch_size} batch'
          f' copies of ensembles of {self.ensemble_size}.'
      )
    steps, remainder = divmod(self.schedule.interval, self.model.timestep)
    if remainder or steps < 1:
      raise ValueError(
          f'The interval between outputs {self.schedule.interval} is not a'
          f' positive multiple of the model timestep {self.model.timestep}.'
      )
    self._steps_per_output = int(steps)
    spmd_mesh = self.mesh.spmd_mesh
    shape = dict(spmd_mesh.shape) if spmd_mesh is not None else {}
    if spatial := {a: n for a, n in shape.items() if a in 'zxy' and n > 1}:
      raise ValueError(
          f'A free run cannot shard fields spatially, over mesh axes {spatial}.'
      )
    batch_devices = shape.get('batch', 1)
    ensemble_devices = shape.get('ensemble', 1)
    if self.batch_size % batch_devices:
      raise ValueError(
          f'Batch size {self.batch_size} is not a multiple of the'
          f' {batch_devices} devices of the batch axis.'
      )
    if self.ensemble_size % ensemble_devices:
      raise ValueError(
          f'Ensemble size {self.ensemble_size} is not a multiple of the'
          f' {ensemble_devices} devices of the ensemble axis.'
      )
    # The members of each device.
    self._batch = cx.SizedAxis('batch', self.batch_size // batch_devices)
    self._ensemble = cx.SizedAxis(
        'ensemble', self.ensemble_size // ensemble_devices
    )
    self._local_axes = {'batch': self._batch, 'ensemble': self._ensemble}
    self._global_axes = {
        'batch': cx.SizedAxis('batch', self.batch_size),
        'ensemble': cx.SizedAxis('ensemble', self.ensemble_size),
    }
    self._level_indices = {}
    for name, field in self.statistics.fields.items():
      coord = self.queries[field.data_key][field.variable]
      levels = cx.coords.extract(coord, coordinates.PressureLevels)
      self._level_indices[name] = (
          levels.dims[0],
          _level_index(levels.centers, field.level),
      )
    self._graphdef, _, _ = nnx.split(self.unsharded_model, nnx.Param, ...)
    _, _, non_params = nnx.split(self.model, nnx.Param, ...)
    self._non_params = train_utils.ensure_replicated(non_params, mesh=spmd_mesh)
    self._init = jax.jit(self._init_fn)
    self._chunk = jax.jit(self._chunk_fn)
    # Compiled chunks, by number of outputs.
    self._compiled = {}

  def _accumulator_specs(self) -> dict[str, object]:
    """Returns the shardings of the running sums of `zeros_accumulator`."""
    spec = jax.sharding.PartitionSpec
    members = spec('batch', 'ensemble')
    return {
        'alive': members,
        'finite_outputs': members,
        'series': {
            name: spec(None, 'batch', 'ensemble')
            for name in self.statistics.series
        },
        'maps': {name: members for name in self.statistics.time_mean_rmse},
    }

  def _per_device(self, fn, in_specs, out_specs):
    """Returns `fn` run on each device's members, or on all without a mesh."""
    if self.mesh.spmd_mesh is None:
      return fn
    # Members are independent, so no value is shared across devices and the
    # check of which values vary across them is not needed. It also rejects
    # terrax's diagnostics, whose `lax.cond` branches differ in whether their
    # output varies (a broadcast constant against a per-member value).
    return jax.shard_map(
        fn,
        mesh=self.mesh.spmd_mesh,
        in_specs=in_specs,
        out_specs=out_specs,
        check_vma=False,
    )

  def _copied(self, data: Datasets) -> Datasets:
    """Returns `data` of one sample copied to every batch slot of a device."""

    def copy(field: cx.Field) -> cx.Field:
      if 'batch' in field.dims:
        raise ValueError(f'Data of the free run has a batch dimension: {field}')
      return field.broadcast_like(
          cx.coords.compose(self._batch, field.coordinate)
      )

    return jax.tree.map(copy, data, is_leaf=cx.is_field)

  def _compiled_chunk(self, args):
    """Returns the chunk compiled for `args`, checking its collectives."""
    count = int(args[4].shape[0])
    if count not in self._compiled:
      compiled = self._chunk.lower(*args).compile()
      hlo = compiled.as_text()
      counts = {op: n for op, n in collective_counts(hlo).items() if n}
      sources = collective_sources(hlo)
      logging.info(
          'Free run: compiled a chunk of %d outputs, collectives %s%s',
          count,
          counts or 'none',
          ''.join(f'\n  {s}' for s in sources),
      )
      if counts:
        raise RuntimeError(
            f'The free run chunk of {count} outputs has collectives {counts},'
            ' though its members are independent. Running it could deadlock.'
            ' The first ones come from:\n  '
            + '\n  '.join(sources)
        )
      self._compiled[count] = compiled
    return self._compiled[count]

  def _merge(self, params, non_params) -> model_lib.Model:
    return nnx.merge(self._graphdef, params, non_params, copy=True)

  def _axes(self) -> cx.Coordinate:
    return cx.coords.compose(self._batch, self._ensemble)

  def _vectorized(self, fn, axes):
    return module_utils.vectorize_module_fn(
        fn, {}, axes, allow_non_vector_axes=True, mesh=parallelism.Mesh()
    )

  def _init_local(self, params, non_params, inputs, forcings, keys):
    """Returns the initial states of one device's members."""
    model = self._merge(params, non_params)
    inputs, forcings = self._copied(inputs), self._copied(forcings)
    axes = self._axes()
    rng = cx.field(keys, axes)
    init = data_loading.sel_init_fields(inputs)
    initial_state = self._vectorized(
        lambda m, *args: m.initial_state(*args), axes
    )
    return initial_state(model, init, forcings, rng)

  def _init_fn(self, params, non_params, inputs, forcings):
    keys = train_utils.batch_and_ensemble_parallel_rng_key(
        batch_size=self.batch_size,
        ensemble_size=self.ensemble_size,
        seeds=(self.seed,),
        mesh=None,
    )
    local_keys = jax.ShapeDtypeStruct(self._axes().shape, keys.dtype)
    shapes = jax.eval_shape(
        self._init_local, params, non_params, inputs, forcings, local_keys
    )
    treedef, local_coords, _ = _split_fields(shapes)

    def init(*args):
      return _split_fields(self._init_local(*args))[2]

    replicated = jax.sharding.PartitionSpec()
    members = jax.sharding.PartitionSpec('batch', 'ensemble')
    arrays = self._per_device(
        init,
        in_specs=(replicated,) * 4 + (members,),
        out_specs=[_member_spec(c) for c in local_coords],
    )(params, non_params, inputs, forcings, keys)
    coords = [_resized(c, self._global_axes) for c in local_coords]
    return _join_fields(treedef, coords, arrays)

  def _maps(self, observation) -> dict[str, jax.Array]:
    maps = {}
    for name, field in self.statistics.fields.items():
      dim, index = self._level_indices[name]
      values = observation[field.data_key][field.variable]
      values = values.order_as(
          'batch', 'ensemble', dim, 'longitude', 'latitude'
      ).data
      maps[name] = values[:, :, index]
    return maps

  def _chunk_local(
      self, params, non_params, state, forcings, quarters, reference, acc
  ):
    """Returns the states and sums of one device's members after a chunk."""
    model = self._merge(params, non_params)
    forcings = self._copied(forcings)
    axes = self._axes()
    model_step = self._vectorized(lambda m, *args: m.step(*args), axes)
    model_observe = self._vectorized(lambda m, *args: m.observe(*args), axes)

    def body(model, carry, quarter):
      state, acc = carry
      for _ in range(self._steps_per_output):
        state = model_step(model, state, forcings)
      observation = model_observe(model, state, self.queries, forcings)
      finite = _members_finite(observation, ('batch', 'ensemble'))
      acc = accumulate(
          acc,
          finite,
          self._maps(observation),
          quarter,
          reference,
          self.statistics,
      )
      return (state, acc), None

    (state, acc), _ = nnx.scan(
        body, in_axes=(None, nnx.Carry, 0), out_axes=(nnx.Carry, 0)
    )(model, (state, acc), quarters)
    return state, acc

  def _chunk_fn(
      self, params, non_params, state, forcings, quarters, reference, acc
  ):
    treedef, coords, arrays = _split_fields(state)
    local_coords = [_resized(c, self._local_axes) for c in coords]

    def chunk(params, non_params, arrays, *args):
      state = _join_fields(treedef, local_coords, arrays)
      state, acc = self._chunk_local(params, non_params, state, *args)
      return _split_fields(state)[2], acc

    replicated = jax.sharding.PartitionSpec()
    state_specs = [_member_spec(c) for c in coords]
    acc_specs = self._accumulator_specs()
    arrays, acc = self._per_device(
        chunk,
        in_specs=(replicated, replicated, state_specs)
        + (replicated,) * 3
        + (acc_specs,),
        out_specs=(state_specs, acc_specs),
    )(params, non_params, arrays, forcings, quarters, reference, acc)
    return _join_fields(treedef, coords, arrays), acc

  def _placed(self, tree, specs):
    """Returns the arrays of `tree` placed by `specs`, a prefix of it."""
    spmd_mesh = self.mesh.spmd_mesh
    if spmd_mesh is None:
      return tree

    def place(spec, subtree):
      sharding = jax.sharding.NamedSharding(spmd_mesh, spec)
      return jax.tree.map(lambda x: jax.device_put(x, sharding), subtree)

    return jax.tree.map(place, specs, tree)

  def run(
      self, params: nnx.State
  ) -> tuple[model_lib.ModelState, dict[str, object], int]:
    """Runs the members with `params`, until the end or all are non-finite.

    Returns:
      The final states, the accumulator of `zeros_accumulator`, as numpy
      arrays, and the number of chunks run.
    """
    if self.matmul_precision is None:
      return self._run(params)
    with jax.default_matmul_precision(self.matmul_precision):
      return self._run(params)

  def _run(
      self, params: nnx.State
  ) -> tuple[model_lib.ModelState, dict[str, object], int]:
    replicated = jax.sharding.PartitionSpec()
    quarters = self.schedule.quarters()
    reference = self._placed(device_reference(self.reference), replicated)
    acc = self._placed(
        zeros_accumulator(
            (self.batch_size, self.ensemble_size),
            self.statistics,
            self.schedule.quarter_count(),
        ),
        self._accumulator_specs(),
    )
    state = None
    scored = np.zeros(self.batch_size * self.ensemble_size, bool)
    scored[: self.members] = True
    chunks = 0
    for first, count in self.schedule.chunks():
      inputs, forcings = self.chunk_data(first, count)
      if state is None:
        state = self._init(params, self._non_params, inputs, forcings)
      args = (
          params,
          self._non_params,
          state,
          forcings,
          self._placed(quarters[first : first + count], replicated),
          reference,
          acc,
      )
      state, acc = self._compiled_chunk(args)(*args)
      chunks += 1
      alive = np.asarray(jax.device_get(acc['alive'])).reshape(-1)
      logging.info(
          'Free run: %d of %d outputs, %d of %d members finite.',
          first + count,
          self.schedule.outputs,
          (alive & scored).sum(),
          self.members,
      )
      if not (alive & scored).any():
        break
    return state, jax.device_get(acc), chunks


def check_times(
    datasets: Mapping[str, xarray.Dataset],
    keys: Sequence[str],
    start: np.datetime64,
    end: np.datetime64,
    interval: np.timedelta64,
) -> None:
  """Raises unless datasets `keys` have every time from `start` to `end`."""
  needed = pd.date_range(
      pd.Timestamp(start), pd.Timestamp(end), freq=pd.Timedelta(interval)
  )
  for key in keys:
    times = datasets[key].indexes['time']
    if missing := len(needed.difference(times)):
      raise ValueError(
          f'Dataset {key!r} lacks {missing} of the times from {start} to {end}'
          f' every {interval} of the free run; it has {times[0]} to'
          f' {times[-1]}.'
      )
