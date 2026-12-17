"""Trains a `Model` as a YAML configuration describes.

Usage::

  python -m neuralgcm.plus.train config.yaml [--override KEY=VALUE ...]

Each override sets the entry of the configuration at dotted path KEY, such as
``experiment_dir`` or ``stages.0.steps``, to VALUE parsed as YAML.

Sharding over devices and rematerialization depend on the devices of a
launch, not the experiment, so they are flags rather than part of the
configuration, see `Parallelism`: ``--z_shards``, ``--x_shards``,
``--y_shards``, ``--field_partitions`` and ``--remat``, e.g. ``--remat all``
or ``--remat step,observe``. Ensembles are sharded over as many devices as
their size allows, and batches over the rest.

The configuration is a `TrainConfig`. Training runs its stages in order, saving
checkpoints of the training state and of the model's normalization statistics
to the experiment directory, and resumes
from the latest checkpoint there if there is one. A resumed stage draws batches
from the start of its sample order, as terrax's `RolloutTrainer` does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import faulthandler
import fnmatch
import functools
import math
import os
import time
import types
from typing import Any, Literal
import uuid

from absl import app
from absl import flags
from absl import logging
import coordax as cx
import dacite
from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import free_run as free_run_lib
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import optimizers
from neuralgcm.plus import partial_init
from neuralgcm.plus import terrax_model
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import training
import numpy as np
import optax
import orbax.checkpoint as ocp
import pandas as pd
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import field_utils
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import scales
from terrax.core import spherical_harmonics
from terrax.core import transforms
from terrax.core import typing
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.metrics import probabilistic_metrics
from terrax.metrics import scaling
from terrax.metrics import weighting
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import trainer as terrax_trainer
import wandb
import xarray
import yaml

_OVERRIDES = flags.DEFINE_multi_string(
    'override',
    [],
    'KEY=VALUE setting the configuration entry at dotted path KEY, such as'
    ' stages.0.steps, to VALUE parsed as YAML (write floats in exponent form'
    ' with a decimal point, e.g. 1.0e-4). May be repeated.',
)

_Z_SHARDS = flags.DEFINE_integer(
    'z_shards', 1, 'Devices sharding the z axis of the parallelism mesh.'
)
_X_SHARDS = flags.DEFINE_integer(
    'x_shards', 1, 'Devices sharding the x axis of the parallelism mesh.'
)
_Y_SHARDS = flags.DEFINE_integer(
    'y_shards', 1, 'Devices sharding the y axis of the parallelism mesh.'
)
_FIELD_PARTITIONS = flags.DEFINE_string(
    'field_partitions',
    '{horizontal: {}, vertical: {}}',
    'YAML mapping of each schema to the mesh axis each dimension of fields is'
    ' sharded over, e.g. "{horizontal: {longitude: x}, vertical: {}}".',
)
_FREE_RUN_ONLY = flags.DEFINE_bool(
    'free_run_only',
    False,
    'Runs only the free runs of free_run_evals, from the initial parameters'
    ' after calibration, logging their metrics, and exits: no training,'
    ' checkpoints, metrics files or wandb run. For checking a free run on the'
    ' devices of a launch.',
)
_TRACEBACK_EVERY = flags.DEFINE_integer(
    'traceback_every',
    0,
    'If positive, logs the Python traceback of every thread every this many'
    ' seconds, to locate a run that hangs. 0 logs none.',
)
_REMAT_PARTS = ('step', 'observe', 'process')
_REMAT = flags.DEFINE_list(
    'remat',
    [],
    'Parts of a rollout to rematerialize, which saves memory by computing'
    ' their intermediate values again in the backward pass: "all", or a'
    ' comma-separated list of "step" (each model step), "observe" (each'
    ' observation of model states) and "process" (each processing of'
    ' predictions and targets). Other parts keep their values in device'
    ' memory, which is fastest. See training.RematConfig.',
)
flags.register_validator(
    'remat',
    lambda parts: set(parts) <= {'all', *_REMAT_PARTS},
    message=f'--remat must be "all" or a list of {", ".join(_REMAT_PARTS)}.',
)

Specs = dict[str, dict[str, cx.Coordinate]]

_LOSS_DIMS = (
    'ensemble',
    'batch',
    'timedelta',
    'pressure',
    'sigma',
    'longitude',
    'latitude',
    'longitude_wavenumber',
    'total_wavenumber',
)


def _open(path: str) -> xarray.Dataset:
  if path.endswith('.nc'):
    return xarray.open_dataset(path)
  return xarray.open_zarr(path, chunks=None)


def _coordinate(dataset: xarray.Dataset, name: str) -> cx.Coordinate:
  """Returns the coordinate of variable `name` at one time of `dataset`."""
  values = dataset[name].isel(time=0, drop=True)
  return xarray_utils.from_xarray(values).coordinate


def _target_coords(
    datasets: Mapping[str, xarray.Dataset], targets: Mapping[str, Sequence[str]]
) -> Specs:
  """Returns the coordinates of target variables in `datasets`."""
  return {
      key: {name: _coordinate(datasets[key], name) for name in names}
      for key, names in targets.items()
  }


def _queries_spec(coords: Specs) -> data_specs.QueriesSpec:
  """Returns queries of target variables of coordinates `coords`."""
  # Copies the dicts, which are invariant in their value types.
  return {k: {n: c for n, c in v.items()} for k, v in coords.items()}


def _levels(
    coord: cx.Coordinate,
) -> coordinates.PressureLevels | coordinates.SigmaLevels | None:
  """Returns the vertical levels of `coord`, or None if it has none."""
  # Targets are data on pressure or sigma levels, not on the model's
  # coordinates, so they have no shared vertical axis type to extract.
  levels = [
      ax
      for ax in coord.axes
      if isinstance(ax, (coordinates.PressureLevels, coordinates.SigmaLevels))
  ]
  return levels[0] if levels else None


@dataclasses.dataclass
class TimeSlice:
  """Range of times of a dataset, which includes both of its ends.

  Times are dates or datetimes as pandas reads them, such as '1979',
  '2005-01-30' or '2020-01-01T06'. A time that names a whole period includes all
  of it, so that '1979' to '2023' is from the start of 1979 to the end of 2023.

  Parameters:
    start: First time of the range.
    end: Last time of the range.
  """

  start: str
  end: str

  def __post_init__(self):
    for name, value in (('start', self.start), ('end', self.end)):
      try:
        pd.Timestamp(value)
      except ValueError as e:
        raise ValueError(f'{name} must be a time, got {value!r}.') from e

  def as_tuple(self) -> tuple[str, str]:
    """Returns the start and end, as terrax's data loaders take a slice."""
    return (self.start, self.end)


@dataclasses.dataclass
class DataConfig:
  """Datasets read in training.

  Parameters:
    datasets: Path of each dataset, by data key: netCDF if it ends in `.nc`,
      and zarr otherwise. Datasets have a `time` dimension.
    time_slice: First and last initial times of training samples, or all
      times if unset.
    time_sample_offset: Interval between candidate initial times.
    batch_size: Number of samples in a batch, over all devices. A multiple
      of the size of the batch axis of the parallelism mesh, see
      `Parallelism`.
    shuffle_buffer_size: Bytes of data shuffled together.
    seed: Seed of the order of samples.
  """

  datasets: dict[str, str]
  time_slice: TimeSlice | None = None
  time_sample_offset: str = '6h'
  batch_size: int = 1
  shuffle_buffer_size: int = 2**30
  seed: int = 0

  def __post_init__(self):
    if self.batch_size < 1:
      raise ValueError(f'batch_size must be positive, got {self.batch_size}.')

  def open(self) -> dict[str, xarray.Dataset]:
    return {k: _open(path) for k, path in self.datasets.items()}

  def batches(
      self,
      loader: data_loading.DataLoader,
      inputs_spec: Specs,
      forcings_spec: Specs,
  ) -> Iterator[tuple[training.Datasets, training.Datasets]]:
    """Returns batches of inputs and forcings of `loader`'s datasets."""
    return loader.build_train_inputs(
        inputs_spec,
        forcings_spec,
        batch_size_per_device=batch_size_per_device(
            self.batch_size, loader.parallelism_mesh
        ),
        shuffle_buffer_size_in_bytes=self.shuffle_buffer_size,
        dataset_rng_seed=self.seed,
        time_sample_offset=timesteps_lib.parse_timedelta(
            self.time_sample_offset
        ),
        dataset_time_slice=(
            self.time_slice.as_tuple() if self.time_slice else None
        ),
    )


@dataclasses.dataclass
class TargetsConfig:
  """Targets of one dataset, and the weights of their losses.

  Parameters:
    variables: Weight of the CRPS of each target variable, by name.
    weight: Weight of the dataset's loss in the total loss.
    scales: Name of a loss scale table of the model data. Targets and predictions
      are multiplied by their variable's scale before their CRPS is taken, so
      scales are about the inverse of a typical CRPS. Every target needs one.
    scale_interpolation: Space vertical profiles of scales are interpolated in.
      Linear by default, as the demo interpolates its loss scales.
    min_level: Level below which scales are zero, leaving those levels out of
      the loss. Only for targets on vertical levels.
    skip_nan: Whether NaN values are left out of the loss. Their weights still
      count in its mean, so they count as zero loss.
  """

  variables: dict[str, float]
  weight: float = 1.0
  scales: str | None = None
  scale_interpolation: Literal['linear', 'log'] = 'linear'
  min_level: float | None = None
  skip_nan: bool = False

  def __post_init__(self):
    if not self.variables:
      raise ValueError('Targets need at least one variable.')
    if self.min_level is not None and self.scales is None:
      raise ValueError('min_level needs scales.')

  def _scales(
      self,
      table_name: str,
      coords: dict[str, cx.Coordinate],
      model_data: model_data_lib.ModelData,
  ) -> dict[str, cx.Field]:
    table = model_data.scale_table(table_name)
    scales = {}
    for name in self.variables:
      if name not in table:
        raise ValueError(f'Scale table {table_name!r} has no {name!r}.')
      levels = _levels(coords[name])
      scale = model_data_lib.scale_field(
          table[name], levels, self.scale_interpolation
      )
      if self.min_level is not None:
        if levels is None:
          raise ValueError(
              f'min_level is set, but target {name!r} has no vertical levels.'
          )
        scale = field_utils.zero_mask_axis_outliers(
            scale, levels, self.min_level
        )
      scales[name] = scale
    return scales

  def build(
      self,
      coords: dict[str, cx.Coordinate],
      model_data: model_data_lib.ModelData,
      weight_by: Sequence[weighting.Weighting],
      scale_by: Sequence[scaling.ScaleFactor],
  ) -> evaluators.Evaluator:
    """Returns the evaluator of the loss of targets on `coords`."""
    getters: dict[str, typing.Transform] | None = None
    if self.scales is not None:
      getters = {
          'crps': transforms.ScaleFields(
              self._scales(self.scales, coords, model_data)
          )
      }
    return evaluators.Evaluator(
        metrics={'crps': probabilistic_losses.CRPS(dict(self.variables))},
        getters=getters,
        aggregators={
            'crps': aggregation.Aggregator(
                dims_to_reduce=_LOSS_DIMS,
                weight_by=list(weight_by),
                scale_by=list(scale_by),
                skipna=self.skip_nan,
                keep_weights_for_nans=self.skip_nan,
            )
        },
    )


@dataclasses.dataclass
class WavenumberWeightingConfig:
  """Weights of spectral losses that fall from 1 to 0 with total wavenumber.

  Parameters:
    cutoff_wavenumber: Total wavenumber from which weights are zero.
    inflection_factor: Total wavenumber of the steepest fall, as a fraction of
      the cutoff.
    width_factor: Width of the fall, as a fraction of the cutoff.
  """

  cutoff_wavenumber: float
  inflection_factor: float = 0.7
  width_factor: float = 0.1

  def build(self) -> weighting.SigmoidWavenumberWeighting:
    return weighting.SigmoidWavenumberWeighting(
        cutoff_wavenumber=self.cutoff_wavenumber,
        inflection_factor=self.inflection_factor,
        width_factor=self.width_factor,
    )


@dataclasses.dataclass
class LeadTimeScalingConfig:
  """Scales of losses inversely proportional to an expected error growth.

  See terrax's `GeneralizedLeadTimeScaler`, whose parameters these are.

  Parameters:
    base_squared_error_in_hours: Lead time before the expected variance of
      errors grows about linearly.
    asymptotic_squared_error_in_hours: Lead time at which the expected variance
      of errors starts to level off, or unset if it does not.
    asymptotic_norm: Mean scale of very long rollouts, relative to that of
      short ones, or unset to keep the mean scale 1.
    norm_transition_timescale_in_hours: Rollout length at which the mean scale
      is halfway to `asymptotic_norm`.
    norm_transition_power: Power of the rollout length in the mean scale.
  """

  base_squared_error_in_hours: float
  asymptotic_squared_error_in_hours: float | None = None
  asymptotic_norm: float | None = None
  norm_transition_timescale_in_hours: float | None = None
  norm_transition_power: float = 1.0

  def build(self) -> scaling.GeneralizedLeadTimeScaler:
    return scaling.GeneralizedLeadTimeScaler(
        base_squared_error_in_hours=self.base_squared_error_in_hours,
        asymptotic_squared_error_in_hours=self.asymptotic_squared_error_in_hours,
        asymptotic_norm=self.asymptotic_norm,
        norm_transition_timescale_in_hours=self.norm_transition_timescale_in_hours,
        norm_transition_power=self.norm_transition_power,
    )


@dataclasses.dataclass
class LossConfig:
  """Weighted sum of the CRPS of targets of several datasets.

  The CRPS of each target is averaged over ensembles, the batch, target times,
  vertical levels and the horizontal grid, weighting grid cells by area.
  With `spectral`, the loss also scores the spherical harmonic coefficients of
  each target, under the key `modal_{key}` and with its dataset's weights.
  Wavenumber weights and scales apply only to these spectral losses.

  Parameters:
    targets: Targets by data key.
    spectral: Whether to also score spherical harmonic coefficients of targets,
      on the grid matching each target's grid with linear truncation.
    wavenumber_weighting: Weights of spectral losses by total wavenumber.
    wavenumber_scaling_power: Power of the number of spherical harmonics over
      4π each spectral loss is scaled by. A power of 0.5 makes the CRPS of
      coefficients comparable to that of grid values.
    lead_time_scaling: Scales of losses by lead time.
  """

  targets: dict[str, TargetsConfig]
  spectral: bool = False
  wavenumber_weighting: WavenumberWeightingConfig | None = None
  wavenumber_scaling_power: float | None = None
  lead_time_scaling: LeadTimeScalingConfig | None = None

  def __post_init__(self):
    if not self.targets:
      raise ValueError('The loss needs at least one dataset of targets.')
    spectral_only = self.wavenumber_weighting, self.wavenumber_scaling_power
    if not self.spectral and any(x is not None for x in spectral_only):
      raise ValueError('Wavenumber weights and scales need spectral losses.')

  def build(
      self, coords: Specs, model_data: model_data_lib.ModelData
  ) -> evaluators.NestedEvaluators:
    """Returns the loss evaluator for targets on `coords`."""
    weight_by: list[weighting.Weighting] = [weighting.GridAreaWeighting()]
    if self.wavenumber_weighting is not None:
      weight_by.append(self.wavenumber_weighting.build())
    scale_by: list[scaling.ScaleFactor] = []
    if self.wavenumber_scaling_power is not None:
      scale_by.append(scaling.WavenumberScaler(self.wavenumber_scaling_power))
    if self.lead_time_scaling is not None:
      scale_by.append(self.lead_time_scaling.build())
    evaluators_by_key = {}
    weights = {}
    for key, targets in self.targets.items():
      evaluator = targets.build(coords[key], model_data, weight_by, scale_by)
      keys = [key, f'modal_{key}'] if self.spectral else [key]
      for k in keys:
        evaluators_by_key[k] = evaluator
        weights[k] = targets.weight
    return evaluators.NestedEvaluators(
        evaluators_by_key,
        evaluator_weights=weights,
        default_evaluator=evaluators.Evaluator.empty(),
    )

  def process_observations(
      self, mesh: parallelism.Mesh | None = None
  ) -> training.ProcessObservations:
    """Returns the transform adding spectral targets, see `spectral`.

    Args:
      mesh: Mesh sharding spectral targets by its 'horizontal' schema.
        Defaults to an unsharded mesh.
    """
    if not self.spectral:
      return transforms.Identity()
    mesh = mesh or parallelism.Mesh()
    to_modal = transforms.Sequential([
        transforms.ToModal(
            spherical_harmonics.YlmMapper(
                truncation_rule='linear',
                mesh=mesh,
                radius=scales.RADIUS.m,
                basis_as_jax_arrays=True,
            )
        ),
        transforms.ShardFields(mesh=mesh, schema='horizontal'),
    ])
    process_map: dict[
        types.EllipsisType | str, transforms.TransformWithOptionalKey
    ] = {}
    for key in self.targets:
      process_map[key] = (key, transforms.Identity())
      process_map[f'modal_{key}'] = (key, to_modal)
    return transforms.NestedTransform(
        process_map, default_transform=transforms.Identity()
    )


@dataclasses.dataclass
class LearningRateDecayConfig:
  """Exponential decay of the learning rate.

  Parameters:
    transition_begin: Step at which the decay begins.
    transition_steps: Number of steps over which the learning rate is
      multiplied by `decay_rate`.
    decay_rate: Factor of the decay over `transition_steps`.
  """

  transition_begin: int
  transition_steps: int
  decay_rate: float

  def build(self, learning_rate: float) -> optax.Schedule:
    """Returns the learning rate by step, starting at `learning_rate`."""
    return optax.exponential_decay(
        init_value=learning_rate,
        transition_steps=self.transition_steps,
        transition_begin=self.transition_begin,
        decay_rate=self.decay_rate,
    )


@dataclasses.dataclass
class OptimizerConfig:
  """Adam or Muon, with a constant or exponentially decaying learning rate.

  Muon (`optimizers.muon`) updates the kernels of dense and convolutional
  layers with both sides of at least `optimizers.MIN_MUON_SIDE`, and Adam the
  other parameters. Its optimizer state differs from Adam's, so a run uses
  one type from its start.

  Parameters:
    type: The optimizer.
    learning_rate: Initial learning rate of Adam, which with Muon updates the
      parameters Muon does not.
    b1: Decay rate of Adam's moving average of gradients.
    b2: Decay rate of Adam's moving average of squared gradients.
    eps: Term added to Adam's denominator for numerical stability.
    decay: Decay of the learning rates, or unset for constant ones.
    muon_learning_rate: Initial learning rate of the parameters Muon updates,
      on Adam's scale. Only for Muon, which needs it.
    max_grad_norm: Global norm the gradient is clipped to before the
      optimizer sees it (`optax.clip_by_global_norm`), or unset for no
      clipping. Muon's orthogonalized updates do not depend on the scale of
      the gradient, so with Muon clipping limits the updates of the Adam
      group and the weight of one large gradient in Muon's momentum.
    skip_non_finite: Whether a step whose loss or gradient global norm is not
      finite is skipped: the parameters, the optimizer state (and with it the
      step count of the learning rate schedules) and the moving average of
      parameters stay as they were. Skipped steps are counted and logged as
      `skipped_steps`.
  """

  type: Literal['adam', 'muon'] = 'adam'
  learning_rate: float = 5e-4
  b1: float = 0.9
  b2: float = 0.95
  eps: float = 1e-6
  decay: LearningRateDecayConfig | None = None
  muon_learning_rate: float | None = None
  max_grad_norm: float | None = None
  skip_non_finite: bool = False

  def __post_init__(self):
    if self.type not in ('adam', 'muon'):
      raise ValueError(f'type must be adam or muon, got {self.type!r}.')
    if (self.type == 'muon') != (self.muon_learning_rate is not None):
      raise ValueError('muon_learning_rate is needed by Muon, and only Muon.')
    if self.max_grad_norm is not None and not self.max_grad_norm > 0:
      raise ValueError(
          f'max_grad_norm must be positive, got {self.max_grad_norm}.'
      )

  def _schedule(self, learning_rate: float) -> optax.ScalarOrSchedule:
    if self.decay is None:
      return learning_rate
    return self.decay.build(learning_rate)

  def build(self) -> optax.GradientTransformation:
    """Returns the optimizer.

    Clipping keeps no state, so the optimizer state has the same arrays with
    and without it, and a checkpoint of one restores into the other.
    """
    learning_rate = self._schedule(self.learning_rate)
    if self.type == 'muon':
      assert self.muon_learning_rate is not None
      optimizer = optimizers.muon(
          learning_rate=self._schedule(self.muon_learning_rate),
          adam_learning_rate=learning_rate,
          b1=self.b1,
          b2=self.b2,
          eps=self.eps,
      )
    else:
      optimizer = optax.chain(
          optax.scale_by_adam(b1=self.b1, b2=self.b2, eps=self.eps),
          optax.scale_by_learning_rate(learning_rate),
      )
    if self.max_grad_norm is None:
      return optimizer
    return optax.chain(optax.clip_by_global_norm(self.max_grad_norm), optimizer)


@dataclasses.dataclass
class TrainableParametersConfig:
  """Parameters that are trained, the others being frozen.

  A parameter is named by its path in the model, see `training.variable_name`,
  e.g. `operators/era5:pressure/module/observation_correction/transforms/0/tower/neural_net/encode/kernel`.
  Patterns are shell-style globs over the whole name, as `fnmatch` matches
  them case-sensitively: `*` matches any characters including `/`, `?` any
  one character and `[...]` one of a set. A parameter is trained if a pattern
  of `include` matches it and no pattern of `exclude` does.

  A frozen parameter keeps its initial value: it gets no gradient, no
  optimizer state and so no update, and its moving average is its value. It
  is saved in checkpoints with the others. Normalization statistics are not
  parameters, and are collected by calibration whatever is trained.

  Parameters:
    include: Patterns of the parameters that are trained.
    exclude: Patterns of parameters that are frozen even though `include`
      matches them.
  """

  include: list[str] = dataclasses.field(default_factory=lambda: ['*'])
  exclude: list[str] = dataclasses.field(default_factory=list)

  def __post_init__(self):
    if not self.include:
      raise ValueError('include needs at least one pattern.')
    for name in ('include', 'exclude'):
      patterns = getattr(self, name)
      if any(not p for p in patterns):
        raise ValueError(f'Patterns of {name} must not be empty.')
      if len(set(patterns)) != len(patterns):
        raise ValueError(f'Patterns of {name} must be unique, got {patterns}.')

  def build(self, model: model_lib.Model) -> nnx.filterlib.Filter:
    """Returns the filter of the trainable parameters of `model`.

    Raises:
      ValueError: If a pattern of `include` matches no parameter of `model`, a
        pattern of `exclude` matches no parameter that `include` does, or no
        parameter is left to train.
    """
    names = training.parameter_names(model)
    paths = dict(
        zip(
            names,
            (p for p, _ in nnx.to_flat_state(nnx.state(model, nnx.Param))),
            strict=True,
        )
    )

    def matches(patterns: list[str], names: Iterable[str], what: str):
      """Returns `names` that `patterns` match, checking each matches one."""
      matched = set()
      for pattern in patterns:
        found = {n for n in names if fnmatch.fnmatchcase(n, pattern)}
        if not found:
          raise ValueError(
              f'Pattern {pattern!r} matches no {what}. Parameters are named by'
              f' their paths in the model, such as {min(paths)!r}.'
          )
        matched |= found
      return matched

    included = matches(self.include, paths, 'parameter')
    excluded = matches(self.exclude, included, 'parameter that include matches')
    trainable = included - excluded
    if not trainable:
      raise ValueError(
          f'exclude {self.exclude} freezes every parameter that include'
          f' {self.include} matches.'
      )
    return nnx.filterlib.PathIn(*(paths[name] for name in sorted(trainable)))


@dataclasses.dataclass(frozen=True)
class Stage:
  """A stage of training: `steps` optimizer steps on rollouts over `timedelta`.

  Attributes:
    steps: Number of optimizer steps.
    timedelta: Initial time and target times of the data of rollouts, which
      cover the pushforward and the scored rollout after it.
    pushforward: Duration rollouts are stepped forward before they are
      scored, see `training.rollout_aggregations`.
    ramp_steps: Number of steps from the stage's start over which the
      pushforward grows to `pushforward`, see `pushforward_at`.
    ramp_levels: Most pushforwards of the ramp, `pushforward` excluded.
    pushforward_probability: Probability that a step has the pushforward of
      `pushforward_at`; the other steps have none, see `step_pushforward`.
  """

  steps: int
  timedelta: coordinates.TimeDelta
  pushforward: np.timedelta64 = np.timedelta64(0, 's')
  ramp_steps: int = 0
  ramp_levels: int = 8
  pushforward_probability: float = 1.0

  @property
  def rollout(self) -> np.timedelta64:
    """The length of the scored rollouts."""
    return self.timedelta.deltas[-1] - self.pushforward

  def pushforward_at(self, offset: int) -> np.timedelta64:
    """Returns the pushforward of the step `offset` steps after the start.

    Over the first `ramp_steps` steps the pushforward grows from 0 in
    `ramp_levels` levels of equal numbers of steps, or as many as the
    pushforward has target intervals if fewer. Each level's pushforward is
    the stage's times the fraction of the ramp before the level, rounded down
    to a multiple of the target interval. With as many levels as intervals,
    that is the pushforward growing linearly over the ramp, rounded down.
    """
    if offset >= self.ramp_steps:
      return self.pushforward
    interval = self.timedelta.deltas[1] - self.timedelta.deltas[0]
    intervals = int(self.pushforward // interval)
    levels = min(self.ramp_levels, intervals)
    level = offset * levels // self.ramp_steps
    return interval * (level * intervals // levels)

  def step_pushforward(
      self, step: int, offset: int, seed: int
  ) -> np.timedelta64:
    """Returns the pushforward of training step `step`, `offset` into the stage.

    With probability `pushforward_probability` it is `pushforward_at(offset)`,
    and otherwise 0. The draw depends only on `seed` and `step`, so a resumed
    run repeats it.
    """
    pushforward = self.pushforward_at(offset)
    if self.pushforward_probability >= 1 or not pushforward:
      return pushforward
    draw = np.random.default_rng([seed, step]).random()
    if draw < self.pushforward_probability:
      return pushforward
    return np.timedelta64(0, 's')


@dataclasses.dataclass
class StageConfig:
  """A stage of training on rollouts of one length.

  Parameters:
    steps: Number of optimizer steps.
    rollout: Length of the scored rollouts, a multiple of `target_interval`.
    target_interval: Interval between target times, a multiple of the model
      timestep. Defaults to `rollout`.
    pushforward: Duration rollouts are stepped forward before the scored
      rollout starts, without being observed or differentiated (the
      pushforward trick of Brandstetter et al. 2022), see
      `training.rollout_aggregations`. Targets are the data at the times
      after it. A non-negative multiple of `target_interval`, since data is
      loaded at evenly spaced times over the pushforward and the rollout.
    pushforward_ramp_steps: Number of steps from the stage's start over which
      the pushforward grows from 0 to `pushforward`, or 0 for the full
      pushforward from the start. Each distinct pushforward compiles its own
      training step, so the ramp has at most `pushforward_ramp_levels`
      levels, see `Stage.pushforward_at`. Data covering the full pushforward
      is loaded throughout, and each step uses the part up to its
      pushforward plus the rollout. The `loss` evaluation uses the full
      pushforward.
    pushforward_ramp_levels: Most pushforwards of the ramp, the full
      pushforward excluded.
    pushforward_probability: Probability that a step has the pushforward (or
      the ramp's); the other steps score the rollout from the initial time,
      on data cut to the rollout. The pushforward computes the initial state
      under `jax.lax.stop_gradient`, so only steps without one train the
      initializer (the encoder). Steps draw it independently, see
      `Stage.step_pushforward`, as Brandstetter et al. 2022 sample the
      unrolling length. Each of the two pushforwards compiles a training
      step.
  """

  steps: int
  rollout: str
  target_interval: str | None = None
  pushforward: str = '0h'
  pushforward_ramp_steps: int = 0
  pushforward_ramp_levels: int = 8
  pushforward_probability: float = 0.5

  def __post_init__(self):
    if self.steps < 1:
      raise ValueError(f'A stage needs at least one step, got {self.steps}.')
    self._timedelta()
    ramp = self.pushforward_ramp_steps
    if ramp < 0 or ramp > self.steps:
      raise ValueError(
          f'pushforward_ramp_steps must be in [0, steps {self.steps}], got'
          f' {ramp}.'
      )
    if ramp and not self._pushforward():
      raise ValueError('pushforward_ramp_steps needs a pushforward.')
    if self.pushforward_ramp_levels < 1:
      raise ValueError(
          'pushforward_ramp_levels must be positive, got'
          f' {self.pushforward_ramp_levels}.'
      )
    if not 0 < self.pushforward_probability <= 1:
      raise ValueError(
          'pushforward_probability must be in (0, 1], got'
          f' {self.pushforward_probability}.'
      )

  def _timedelta(self) -> coordinates.TimeDelta:
    """Returns the initial time and target times of the data of rollouts."""
    rollout = timesteps_lib.parse_timedelta(self.rollout)
    interval_str = self.target_interval or self.rollout
    interval = timesteps_lib.parse_timedelta(interval_str)
    if interval <= np.timedelta64(0, 's'):
      raise ValueError(f'target_interval must be positive, got {interval_str}.')
    count, remainder = divmod(rollout, interval)
    if remainder or count < 1:
      raise ValueError(
          f'rollout {self.rollout} is not a positive multiple of'
          f' target_interval {interval_str}.'
      )
    pushforward = self._pushforward()
    pushforward_count, remainder = divmod(pushforward, interval)
    if remainder or pushforward_count < 0:
      raise ValueError(
          f'pushforward {self.pushforward} is not a non-negative multiple of'
          f' target_interval {interval_str}.'
      )
    count += pushforward_count
    return coordinates.TimeDelta(interval * np.arange(int(count) + 1))

  def _pushforward(self) -> np.timedelta64:
    return timesteps_lib.parse_timedelta(self.pushforward)

  def build(self) -> Stage:
    return Stage(
        self.steps,
        self._timedelta(),
        self._pushforward(),
        self.pushforward_ramp_steps,
        self.pushforward_ramp_levels,
        self.pushforward_probability,
    )


@dataclasses.dataclass
class CalibrationConfig:
  """Collection of normalization statistics before the first training step.

  The statistics of the model's `StreamNorm` modules are collected by stepping
  the model once from samples of the first stage's inputs, by terrax's
  `CollectNormalizationStats`. They are saved in checkpoints, so a resumed run
  keeps them rather than collecting them again.

  Parameters:
    time_slice: Start and end times of the samples.
    batch_count: Number of samples.
    seed: Seed of the keys of the model's random processes.
  """

  time_slice: TimeSlice
  batch_count: int = 10
  seed: int = 0

  def __post_init__(self):
    if self.batch_count < 1:
      raise ValueError(f'batch_count must be positive, got {self.batch_count}.')

  def calibrate(
      self,
      model: model_lib.Model,
      loader: data_loading.DataLoader,
      datasets: Mapping[str, xarray.Dataset],
      targets: Mapping[str, Sequence[str]],
      timedelta: coordinates.TimeDelta,
      time_sample_offset: np.timedelta64,
      skip_initialized: bool = False,
  ) -> None:
    """Sets the statistics of `model` from samples of `loader`.

    Args:
      model: The model, whose statistics are set in place.
      loader: Loader of `datasets`.
      datasets: Datasets by data key.
      targets: Names of target variables, by data key, observed after the
        step.
      timedelta: Initial time and target times of the first stage's rollouts.
      time_sample_offset: Interval between the initial times of samples.
      skip_initialized: Whether `StreamNorm` modules that have statistics,
        such as those restored from a checkpoint, keep them, normalizing
        with them while the others collect theirs. Otherwise all collect
        theirs.
    """
    inputs_spec, forcings_spec = rollout_specs(
        timedelta, model.inputs_spec, model.forcings_spec, targets, datasets
    )
    stage = terrax_trainer.TrainStage(
        duration=0,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=forcings_spec,
        queries_spec=_queries_spec(_target_coords(datasets, targets)),
        # Calibration evaluates no loss; terrax's annotation omits `None`.
        loss=None,  # pyrefly: ignore[bad-argument-type]
        time_sample_offset=time_sample_offset,
        train_time_slice=None,
        eval_time_slice=None,
    )
    start, end = self.time_slice.as_tuple()
    calibrator = model_calibrators.CollectNormalizationStats(
        train_stage_idx=0,
        rng_seed=self.seed,
        time_start=start,
        time_end=end,
        batch_count=self.batch_count,
        skip_initialized=skip_initialized,
    )
    calibrator(
        terrax_model.TerraxModel(model),
        loader,
        terrax_trainer.TrainSchedule([stage]),
    )


@dataclasses.dataclass(frozen=True)
class Parallelism:
  """Sharding and rematerialization of training on the devices of a launch.

  These options trade memory for speed on particular devices, and change
  results only by rounding, so they are set at launch rather than in
  `TrainConfig`: one config runs on different systems.

  Devices form a mesh of `batch`, `ensemble`, `z`, `x` and `y` axes, as
  terrax's `RolloutTrainer` shards, see terrax's `create_spmd_mesh`. The
  ensemble axis has the most devices that divide both the ensemble size and
  the devices not on the z, x and y axes, and the batch axis has the rest.
  Fields are sharded by schemas of partitions of their dimensions over axes of
  the mesh: their `batch` and `ensemble` dimensions over the axes of the same
  names, and other dimensions as `field_partitions` describes.

  Parameters:
    z_shards: Size of the z axis.
    x_shards: Size of the x axis.
    y_shards: Size of the y axis.
    field_partitions: Mesh axis each dimension of fields is sharded over, by
      dimension, for each schema. Training uses the 'horizontal' and
      'vertical' schemas.
    remat: Rematerialization of rollouts in the backward pass.
  """

  z_shards: int = 1
  x_shards: int = 1
  y_shards: int = 1
  field_partitions: dict[str, dict[str, str]] = dataclasses.field(
      default_factory=lambda: {'horizontal': {}, 'vertical': {}}
  )
  remat: training.RematConfig = dataclasses.field(
      default_factory=training.RematConfig
  )

  def __post_init__(self):
    for axis in ('z', 'x', 'y'):
      if (count := getattr(self, f'{axis}_shards')) < 1:
        raise ValueError(f'{axis}_shards must be positive, got {count}.')
    if missing := {'horizontal', 'vertical'} - self.field_partitions.keys():
      raise ValueError(f'field_partitions needs schemas {sorted(missing)}.')
    for schema, partitions in self.field_partitions.items():
      for dim, axis in partitions.items():
        if dim in ('batch', 'ensemble'):
          raise ValueError(
              f'{dim} is sharded over the {dim} axis, so schema {schema!r}'
              ' cannot partition it.'
          )
        if axis not in ('z', 'x', 'y'):
          raise ValueError(
              f'Schema {schema!r} partitions {dim} over {axis!r}, which is not'
              ' a z, x or y axis.'
          )

  def build(self, ensemble_size: int) -> parallelism.Mesh:
    """Returns the mesh of all devices, for ensembles of `ensemble_size`."""
    spatial_shards = self.z_shards * self.x_shards * self.y_shards
    devices, remainder = divmod(jax.device_count(), spatial_shards)
    if remainder or not devices:
      raise ValueError(
          f'{jax.device_count()} devices cannot be divided into z, x and y'
          f' axes of {self.z_shards}, {self.x_shards} and {self.y_shards}.'
      )
    spmd_mesh = terrax_trainer.create_spmd_mesh(
        ensemble_shards=math.gcd(ensemble_size, devices),
        z_shards=self.z_shards,
        x_shards=self.x_shards,
        y_shards=self.y_shards,
    )
    return terrax_trainer.create_training_mesh(spmd_mesh, self.field_partitions)


def _mesh_shape(mesh: parallelism.Mesh | None) -> Mapping[str, int]:
  """Returns the number of devices of each axis of `mesh`, if any."""
  spmd_mesh = mesh.spmd_mesh if mesh is not None else None
  return spmd_mesh.shape if spmd_mesh is not None else {}


def batch_size_per_device(
    batch_size: int, mesh: parallelism.Mesh | None
) -> int:
  """Returns the share of `batch_size` samples of each device of a batch axis.

  Args:
    batch_size: Number of samples in a batch, over all devices.
    mesh: Mesh whose `batch` axis shards batches, if any.
  """
  devices = _mesh_shape(mesh).get('batch', 1)
  per_device, remainder = divmod(batch_size, devices)
  if remainder:
    raise ValueError(
        f'Batch size {batch_size} is not a multiple of the {devices} devices'
        ' of the batch axis of the parallelism mesh.'
    )
  return per_device


@dataclasses.dataclass
class EvalMetricsConfig:
  """RMSE and CRPS of variables of a dataset at pressure levels and lead times.

  As the demo configuration evaluates them, each metric is of one variable at
  one level and one lead time, with statistics averaged over the ensemble, the
  batch and the area-weighted horizontal grid: RMSE is the root of the mean
  squared error of ensemble members, and CRPS that of the ensemble, from
  pairs of its members. Values are keyed
  `{name}.{data_key}.{metric}_P{level}_{lead}h/{variable}`, with `name` the
  evaluation's.

  Parameters:
    variables: Names of variables of the dataset, on pressure levels.
    levels: Pressure levels of the metrics.
    lead_times_in_hours: Lead times of the metrics.
    metrics: Metrics of each variable, level and lead time.
  """

  variables: list[str]
  levels: list[int]
  lead_times_in_hours: list[int]
  metrics: list[Literal['rmse', 'crps']] = dataclasses.field(
      default_factory=lambda: ['rmse', 'crps']
  )

  def __post_init__(self):
    for name in ('variables', 'levels', 'lead_times_in_hours', 'metrics'):
      if not getattr(self, name):
        raise ValueError(f'{name} must not be empty.')
    for metric in self.metrics:
      if metric not in ('rmse', 'crps'):
        raise ValueError(f'metrics must be rmse or crps, got {metric!r}.')

  def build(self) -> evaluators.Evaluator:
    metric_types = {
        'rmse': deterministic_metrics.RMSE(),
        'crps': probabilistic_metrics.CRPS(),
    }
    metrics, getters, aggregators = {}, {}, {}
    for level in self.levels:
      for hours in self.lead_times_in_hours:
        lead_time = weighting.CoordinateMaskWeighting(
            coordinates.TimeDelta(np.array([np.timedelta64(hours, 'h')])),
            masked_value=1.0,
            unmasked_value=0.0,
        )
        aggregator = aggregation.Aggregator(
            dims_to_reduce=_LOSS_DIMS,
            weight_by=[weighting.GridAreaWeighting(), lead_time],
        )
        for name in self.metrics:
          key = f'{name}_P{level}_{hours}h'
          metrics[key] = metric_types[name]
          getters[key] = transforms.Sel({'pressure': level})
          aggregators[key] = aggregator
    return evaluators.Evaluator(
        metrics=metrics, getters=getters, aggregators=aggregators
    )


@dataclasses.dataclass
class EvalConfig:
  """Evaluation of rollouts during training.

  Every `cadence` steps, the model is rolled out on `batches` batches of
  samples from the training data's `time_slice` and from `time_slice`, as
  terrax's `RolloutTrainer` evaluates, with initial times spread evenly over
  the times of day. Metrics are recorded for the training samples (`train`),
  the evaluation samples (`eval`), and the evaluation samples with the moving
  average of parameters (`eval_ema`).

  The most frequent evaluation also records the loss of the current stage's
  rollouts, as an evaluation named `loss`.

  Parameters:
    name: Name of the evaluation, which prefixes the keys of its metrics.
    cadence: Interval in steps between evaluations.
    rollout: Length of rollouts, a multiple of `target_interval`.
    target_interval: Interval between target times, a multiple of the model
      timestep.
    time_slice: First and last initial times of evaluation samples.
    metrics: Metrics of each dataset, by data key.
    batches: Number of batches of samples.
    batch_size: Number of samples in a batch, over all devices. A multiple
      of the size of the batch axis of the parallelism mesh, see
      `Parallelism`.
  """

  name: str
  cadence: int
  rollout: str
  target_interval: str
  time_slice: TimeSlice
  metrics: dict[str, EvalMetricsConfig]
  batches: int = 1
  batch_size: int = 1

  def __post_init__(self):
    if self.name == 'loss':
      raise ValueError('Evaluation name "loss" is the loss evaluation\'s.')
    if self.cadence < 1 or self.batches < 1 or self.batch_size < 1:
      raise ValueError('cadence, batches and batch_size must be positive.')
    if not self.metrics:
      raise ValueError('An evaluation needs metrics of at least one dataset.')
    # A lead time that is not a target time would weight no observation.
    target_times = list(self.timedelta().deltas[1:])
    for key, metrics in self.metrics.items():
      if missing := [
          hours
          for hours in metrics.lead_times_in_hours
          if np.timedelta64(hours, 'h') not in target_times
      ]:
        raise ValueError(
            f'Lead times {missing} of {key} are not target times of rollouts'
            f' of {self.rollout} every {self.target_interval}.'
        )

  def timedelta(self) -> coordinates.TimeDelta:
    """Returns the initial time and target times of rollouts."""
    return StageConfig(1, self.rollout, self.target_interval).build().timedelta

  def build(self) -> evaluators.NestedEvaluators:
    """Returns the evaluator of the metrics."""
    return evaluators.NestedEvaluators(
        {key: m.build() for key, m in self.metrics.items()},
        default_evaluator=evaluators.Evaluator.empty(),
    )


@dataclasses.dataclass
class FreeRunFieldConfig:
  """A map of a variable at a pressure level, observed in free runs.

  Parameters:
    variable: Name of the variable, a loss target of `data_key`, since free
      runs observe the loss targets.
    level: Pressure level, in the units of the dataset's levels (hPa).
    data_key: Key of the dataset.
  """

  variable: str
  level: float
  data_key: str = 'era5:pressure'


def _free_run_fields() -> dict[str, FreeRunFieldConfig]:
  return {
      't850': FreeRunFieldConfig('temperature', 850.0),
      'z500': FreeRunFieldConfig('geopotential', 500.0),
      'u850': FreeRunFieldConfig('u_component_of_wind', 850.0),
  }


@dataclasses.dataclass
class FreeRunEvalConfig:
  """A free run of the moving average of parameters during training.

  Every `cadence` steps, an ensemble of `members` is initialized from the data
  at `start` and stepped forward for `duration`, given only the model's
  forcings (sea surface temperature and sea ice), and observed every
  `output_interval`, as an offline one-year stability test runs a saved
  checkpoint; `free_run` defines the statistics as that test does. The run
  steps through `duration` in chunks of `chunk`, loading only each chunk's
  forcings, and stops early once every member has gone non-finite. Statistics
  of the data at the same outputs, the reference, are computed once, when the
  evaluation is built.

  Unlike `EvalConfig` evaluations, which evaluate the state after `step`
  training steps when the cadence divides `step + 1`, a free run evaluates
  the state after `step` steps when the cadence divides `step`: the state
  checkpointed at `step`, so a cadence that is a multiple of
  `keep_checkpoint_every` scores only kept checkpoints. A run resumed at such
  a step evaluates it again.

  Metrics are recorded for the moving average (`eval_ema`), keyed
  `{name}.{metric}`, see `free_run.metric_values`:

  * `days_finite/member{i}`, `days_finite_min`: days each member, and the
    least of them, stayed finite.
  * `members_finite`: members finite for the whole duration.
  * `{field}_drift_q{k}`, with `_min` and `_max`: global-mean drift from the
    data of each `drift` field over quarter k, over members finite through
    it.
  * `time_mean_rmse/{field}`: area-weighted RMSE of each `time_mean_rmse`
    field's time-mean map against the data's, over members finite for the
    whole duration.
  * `trade_wind_q{k}`, `trade_wind_q{k}_era5`: the trade-wind index of
    `trade_wind`, over members finite through quarter k, and the data's.
  * `seconds_per_evaluation`: wall time of the run.

  Parameters:
    name: Name of the evaluation, which prefixes the keys of its metrics.
    cadence: Interval in steps between free runs, a multiple of
      `checkpoint_every` and of `keep_checkpoint_every` if set.
    start: Initial time, such as '2020-01-01T00' (quoted in YAML).
    duration: Length of the run, a multiple of `output_interval`.
    members: Number of ensemble members scored, each with its own key.
    seed: Seed of the keys of the members, the same at every evaluation.
    output_interval: Interval between outputs, a multiple of the model
      timestep and of the data's time step.
    chunk: Length of each jitted chunk of the run, a multiple of
      `output_interval`.
    fields: Maps observed for the statistics, by short name.
    drift: Fields whose global-mean drift is recorded by quarter.
    time_mean_rmse: Fields whose time-mean RMSE is recorded.
    trade_wind: Field of 850 hPa zonal wind whose trade-wind index is
      recorded by quarter, if any.
    matmul_precision: jax's default precision of float32 matrix products in
      the run, 'highest' as in the offline test, or unset to keep training's.
  """

  name: str
  cadence: int
  start: str = '2020-01-01T00'
  duration: str = '366d'
  members: int = 6
  seed: int = 0
  output_interval: str = '6h'
  chunk: str = '30d'
  fields: dict[str, FreeRunFieldConfig] = dataclasses.field(
      default_factory=_free_run_fields
  )
  drift: list[str] = dataclasses.field(default_factory=lambda: ['t850'])
  time_mean_rmse: list[str] = dataclasses.field(
      default_factory=lambda: ['z500', 't850', 'u850']
  )
  trade_wind: str | None = 'u850'
  matmul_precision: Literal['default', 'high', 'highest'] | None = 'highest'

  def __post_init__(self):
    if self.name == 'loss':
      raise ValueError('Evaluation name "loss" is the loss evaluation\'s.')
    if self.cadence < 1 or self.members < 1:
      raise ValueError('cadence and members must be positive.')
    if self.matmul_precision not in ('default', 'high', 'highest', None):
      raise ValueError(
          'matmul_precision must be default, high, highest or unset, got'
          f' {self.matmul_precision!r}.'
      )
    try:
      np.datetime64(self.start)
    except ValueError as e:
      raise ValueError(f'start {self.start!r} is not a time.') from e
    interval = self._interval()
    if interval <= np.timedelta64(0, 's'):
      raise ValueError(
          f'output_interval must be positive, got {self.output_interval}.'
      )
    for name in ('duration', 'chunk'):
      value = timesteps_lib.parse_timedelta(getattr(self, name))
      count, remainder = divmod(value, interval)
      if remainder or count < 1:
        raise ValueError(
            f'{name} {getattr(self, name)} is not a positive multiple of'
            f' output_interval {self.output_interval}.'
        )
    used = [*self.drift, *self.time_mean_rmse]
    if self.trade_wind is not None:
      used.append(self.trade_wind)
    if missing := sorted(set(used) - set(self.fields)):
      raise ValueError(f'Free run {self.name} has no fields {missing}.')

  def _interval(self) -> np.timedelta64:
    return timesteps_lib.parse_timedelta(self.output_interval)

  def schedule(self) -> free_run_lib.Schedule:
    interval = self._interval()
    return free_run_lib.Schedule(
        start=np.datetime64(self.start, 's'),
        interval=interval,
        outputs=int(timesteps_lib.parse_timedelta(self.duration) // interval),
        chunk_outputs=int(
            timesteps_lib.parse_timedelta(self.chunk) // interval
        ),
    )

  def statistics(self, coords: Specs) -> free_run_lib.Statistics:
    """Returns the statistics, on the grid of the queries `coords`."""
    grids = set()
    for field in self.fields.values():
      coord = coords[field.data_key][field.variable]
      grids.add(cx.coords.extract(coord, coordinates.LonLatGrid))
    if len(grids) != 1:
      raise ValueError(f'Fields of free run {self.name} are on several grids.')
    (grid,) = grids
    return free_run_lib.Statistics(
        fields={
            name: free_run_lib.MapField(f.data_key, f.variable, f.level)
            for name, f in self.fields.items()
        },
        drift=tuple(self.drift),
        time_mean_rmse=tuple(self.time_mean_rmse),
        trade_wind=self.trade_wind,
        longitude=np.asarray(grid.fields['longitude'].data),
        latitude=np.asarray(grid.fields['latitude'].data),
    )


@dataclasses.dataclass
class WandbConfig:
  """A wandb run that losses and evaluations are logged to.

  The run's id is saved in the experiment directory, as `wandb_run_id`, so
  that a run resumed there, e.g. after preemption, logs to the same wandb run.

  Parameters:
    project: Project of the run.
    entity: Entity of the run, or the default entity of the API key if unset.
    name: Name of the run, or a generated name if unset.
  """

  project: str
  entity: str | None = None
  name: str | None = None


@dataclasses.dataclass
class InitConfig:
  """A checkpoint of another run that a new run starts from.

  By default the run continues the other run: it starts from the checkpoint's
  parameters, optimizer state, moving average of parameters and normalization
  statistics, at its step, so that stages, learning rates and evaluations
  continue from there, as in a resumed run. This needs the model and
  optimizer of the other run, and that run's trainable parameters.

  With `reset_optimizer_state`, the run is a warm start instead: it starts at
  step 0 from the checkpoint's moving average of parameters, the parameters
  that evaluations and free runs use, as both its parameters and their moving
  average, with its own optimizer's new state and its own stages. The
  checkpoint is restored into the model of the other run's config, read from
  `config.yaml` in the parent of `checkpoint_dir`, and copied into this run's
  model by name (see `training.variable_name`), with its normalization
  statistics. With `new_parameters`, this run's model may have parameters and
  statistics the other run's does not, such as those of an added observation
  operator: they keep their initial values, and calibration collects the new
  statistics, leaving the copied ones as they are. Every other variable of
  either model must have one of the same name and shape in the other, so that
  nothing of the checkpoint is dropped or left at its initial value unnamed.

  Only a run with no checkpoint of its own starts from it; a run with one,
  e.g. restarted after preemption, resumes from that.

  Parameters:
    checkpoint_dir: Directory of the other run's checkpoints, the
      `checkpoints` directory of its experiment directory.
    step: Step of the checkpoint.
    reset_optimizer_state: Whether the run is a warm start, as above, rather
      than a continuation of the other run.
    new_parameters: Patterns of the names of this run's parameters and
      normalization statistics that the other run's model does not have,
      matched as `TrainableParametersConfig` matches names. Only with
      `reset_optimizer_state`. Each pattern must match a variable.
  """

  checkpoint_dir: str
  step: int
  reset_optimizer_state: bool = False
  new_parameters: list[str] = dataclasses.field(default_factory=list)

  def __post_init__(self):
    if self.step < 1:
      raise ValueError(f'step must be positive, got {self.step}.')
    if self.new_parameters and not self.reset_optimizer_state:
      raise ValueError('new_parameters needs reset_optimizer_state.')
    if any(not p for p in self.new_parameters):
      raise ValueError('Patterns of new_parameters must not be empty.')
    if len(set(self.new_parameters)) != len(self.new_parameters):
      raise ValueError(
          'Patterns of new_parameters must be unique, got'
          f' {self.new_parameters}.'
      )

  @property
  def is_warm_start(self) -> bool:
    """Whether the run is a warm start, see `reset_optimizer_state`."""
    return self.reset_optimizer_state

  def source_config(self) -> TrainConfig:
    """Returns the config of the other run, beside its checkpoint directory."""
    path = epath.Path(self.checkpoint_dir.rstrip('/')).parent / 'config.yaml'
    if not path.exists():
      raise FileNotFoundError(
          f'No config.yaml beside {self.checkpoint_dir}, which a warm start'
          ' builds the model of the checkpoint from.'
      )
    return TrainConfig.from_dict(yaml.safe_load(path.read_text()))


@dataclasses.dataclass
class TrainConfig:
  """Configuration of training a model.

  Parameters:
    experiment_dir: Directory of checkpoints and of a copy of the config: a
      local path, or a path such as `gs://bucket/dir` of a file system that
      `etils.epath` supports.
    model: The model.
    model_data: Data the model is built from.
    data: Datasets of inputs, forcings and targets.
    loss: Loss of rollouts.
    stages: Stages of training, run in order.
    optimizer: Optimizer of the model's parameters.
    trainable_parameters: Parameters that are trained, the others being
      frozen, or all parameters if unset. A run cannot resume from checkpoints
      of a run that trained other parameters, whose optimizer state is of
      those parameters.
    calibration: Collection of the model's normalization statistics. Needed
      for a model with `StreamNorm` modules, unless resuming.
    evals: Evaluations during training. Their metrics are saved as JSON in
      the `metrics` directory of the experiment directory.
    free_run_evals: Free runs during training, saved with the evaluations.
    wandb: Run that losses and evaluations are also logged to, if any.
    ensemble_size: Number of ensemble members of each sample.
    ema_num_steps: Number of steps the moving average of parameters spans.
    seed: Seed of the model's initial parameters and ensemble keys.
    log_every: Interval in steps between logs of the loss.
    checkpoint_every: Interval in steps between checkpoints. A checkpoint is
      also saved after the last step.
    keep_checkpoint_every: Interval in steps between checkpoints kept for
      good, a multiple of `checkpoint_every`. The two latest checkpoints are
      always kept as well. Defaults to keeping only those.
    init_from: Checkpoint of another run this run starts from, if any.
  """

  experiment_dir: str
  model: model_lib.ModelConfig
  model_data: model_data_lib.ModelDataConfig
  data: DataConfig
  loss: LossConfig
  stages: list[StageConfig]
  optimizer: OptimizerConfig = dataclasses.field(
      default_factory=OptimizerConfig
  )
  trainable_parameters: TrainableParametersConfig | None = None
  calibration: CalibrationConfig | None = None
  evals: list[EvalConfig] = dataclasses.field(default_factory=list)
  free_run_evals: list[FreeRunEvalConfig] = dataclasses.field(
      default_factory=list
  )
  wandb: WandbConfig | None = None
  ensemble_size: int = 2
  ema_num_steps: int = 100
  seed: int = 0
  log_every: int = 10
  checkpoint_every: int = 1000
  keep_checkpoint_every: int | None = None
  init_from: InitConfig | None = None

  def __post_init__(self):
    if not self.stages:
      raise ValueError('Training needs at least one stage.')
    # CRPS estimates the spread of the ensemble from pairs of its members.
    if self.ensemble_size < 2:
      raise ValueError(
          f'ensemble_size must be at least 2, got {self.ensemble_size}.'
      )
    for name in ('ema_num_steps', 'log_every', 'checkpoint_every'):
      if getattr(self, name) < 1:
        raise ValueError(f'{name} must be positive, got {getattr(self, name)}.')
    keep = self.keep_checkpoint_every
    if keep is not None and (keep < 1 or keep % self.checkpoint_every):
      raise ValueError(
          'keep_checkpoint_every must be a positive multiple of'
          f' checkpoint_every {self.checkpoint_every}, got {keep}.'
      )
    if missing := sorted(set(self.loss.targets) - set(self.data.datasets)):
      raise ValueError(f'Loss targets {missing} have no dataset in data.')
    timestep = self.model.timesteps.build().timestep
    for i, stage in enumerate(self.stages):
      if stage.build().pushforward % timestep:
        raise ValueError(
            f'pushforward {stage.pushforward} of stage {i} is not a multiple'
            f' of the model timestep {timestep}.'
        )
    names = [e.name for e in [*self.evals, *self.free_run_evals]]
    if len(set(names)) != len(names):
      raise ValueError(f'Evaluations must have unique names, got {names}.')
    for e in self.evals:
      if missing := sorted(set(e.metrics) - set(self.data.datasets)):
        raise ValueError(
            f'Metrics {missing} of evaluation {e.name} have no dataset in data.'
        )
    for e in self.free_run_evals:
      self._check_free_run(e, timestep)

  def _check_free_run(
      self, e: FreeRunEvalConfig, timestep: np.timedelta64
  ) -> None:
    """Raises if free run `e` does not fit the rest of the config."""
    interval = timesteps_lib.parse_timedelta(e.output_interval)
    if interval % timestep:
      raise ValueError(
          f'output_interval {e.output_interval} of free run {e.name} is not a'
          f' multiple of the model timestep {timestep}.'
      )
    for name in ('checkpoint_every', 'keep_checkpoint_every'):
      every = getattr(self, name)
      if every is not None and e.cadence % every:
        raise ValueError(
            f'cadence {e.cadence} of free run {e.name} is not a multiple of'
            f' {name} {every}, so the checkpoints it scores would not be kept.'
        )
    for field in e.fields.values():
      targets = self.loss.targets.get(field.data_key)
      if targets is None or field.variable not in targets.variables:
        raise ValueError(
            f'Field {field.variable} of {field.data_key} of free run {e.name}'
            ' is not a loss target, which free runs observe.'
        )

  @classmethod
  def from_dict(cls, config: dict) -> TrainConfig:
    return dacite.from_dict(cls, config, config=dacite.Config(strict=True))

  def build(self, options: Parallelism | None = None) -> Training:
    """Returns the training this config describes.

    Args:
      options: Sharding and rematerialization on the devices of this launch.
        Defaults to sharding batches and ensembles only, without
        rematerialization.
    """
    options = options or Parallelism()
    mesh = options.build(self.ensemble_size)
    # Checks that batches divide over the devices before loading anything.
    for batch_size in [
        self.data.batch_size,
        *(e.batch_size for e in self.evals),
    ]:
      batch_size_per_device(batch_size, mesh)
    model_data = self.model_data.load()
    model = self.model.build(mesh, model_data, nnx.Rngs(self.seed))
    datasets = self.data.open()
    targets = {
        key: list(targets.variables)
        for key, targets in self.loss.targets.items()
    }
    coords = _target_coords(datasets, targets)
    trainable_parameters: nnx.filterlib.Filter = nnx.Param
    if self.trainable_parameters is not None:
      trainable_parameters = self.trainable_parameters.build(model)
    trainer = training.Trainer(
        optimizer=self.optimizer.build(),
        loss=self.loss.build(coords, model_data),
        queries_spec=_queries_spec(coords),
        ensemble_axis=cx.SizedAxis('ensemble', self.ensemble_size),
        ema_num_steps=self.ema_num_steps,
        trainable_parameters=trainable_parameters,
        random_process_rng_seed=self.seed,
        process_observations=self.loss.process_observations(mesh),
        mesh=mesh,
        remat=options.remat,
        skip_non_finite=self.optimizer.skip_non_finite,
    )
    loader = data_loading.DataLoader(
        datasets, parallelism_mesh=mesh, loading_partition_schema='horizontal'
    )
    unsharded = None
    if not any(_mesh_shape(mesh).get(a, 1) > 1 for a in 'zxy'):
      # Rolls out each device's samples in evaluations and free runs.
      unsharded = training.Unsharded(
          model=self.model.build(
              parallelism.Mesh(), model_data, nnx.Rngs(self.seed)
          ),
          process_observations=self.loss.process_observations(),
      )
    stages = [stage.build() for stage in self.stages]
    time_sample_offset = timesteps_lib.parse_timedelta(
        self.data.time_sample_offset
    )

    def batches(timedelta):
      inputs_spec, forcings_spec = rollout_specs(
          timedelta, model.inputs_spec, model.forcings_spec, targets, datasets
      )
      return self.data.batches(loader, inputs_spec, forcings_spec)

    def evaluation(
        name: str,
        cadence: int,
        timedelta: coordinates.TimeDelta,
        targets: Mapping[str, Sequence[str]],
        samples: EvalConfig,
        metrics: evaluators.NestedEvaluators | None,
        loss: training.LossEvaluator | None,
        pushforward: np.timedelta64 = np.timedelta64(0, 's'),
    ) -> _Evaluation:
      """Returns an evaluation of rollouts over `timedelta`.

      Args:
        name: Name of the evaluation.
        cadence: Interval in steps between evaluations.
        timedelta: Initial time and target times of rollouts.
        targets: Names of target variables, by data key.
        samples: Evaluation whose batches of samples are evaluated.
        metrics: Evaluator of metrics, if any.
        loss: Evaluator of a loss, if any.
        pushforward: Duration rollouts are stepped forward before they are
          evaluated, see `training.rollout_aggregations`.
      """
      inputs_spec, forcings_spec = rollout_specs(
          timedelta, model.inputs_spec, model.forcings_spec, targets, datasets
      )
      evaluated = [e for e in (metrics, loss) if e is not None]

      def data(time_slice: TimeSlice | None):
        return loader.build_eval_inputs(
            inputs_spec,
            forcings_spec,
            dataset_time_slice=time_slice.as_tuple() if time_slice else None,
            batch_size_per_device=batch_size_per_device(
                samples.batch_size, mesh
            ),
            time_sample_offset=time_sample_offset,
            batch_count=samples.batches,
            balance_diurnal_cycle=True,
        )

      return _Evaluation(
          name=name,
          cadence=cadence,
          metrics=metrics,
          loss=loss,
          step_fn=trainer.eval_step_fn(
              model,
              evaluated,
              _queries_spec(_target_coords(datasets, targets)),
              pushforward,
              unsharded,
          ),
          train_data=data(self.data.time_slice),
          eval_data=data(samples.time_slice),
      )

    def free_run_evaluation(e: FreeRunEvalConfig) -> _FreeRunEvaluation:
      """Returns the free run `e`, computing its reference statistics."""
      if unsharded is None:
        raise ValueError(
            f'Free run {e.name} cannot run with fields sharded spatially.'
        )
      schedule = e.schedule()
      statistics = e.statistics(coords)
      interval = schedule.interval
      free_run_lib.check_times(
          datasets,
          sorted({f.data_key for f in e.fields.values()} | forcing_keys),
          schedule.start,
          schedule.times()[-1],
          interval,
      )
      for f in e.fields.values():
        for dim, values in [
            ('longitude', statistics.longitude),
            ('latitude', statistics.latitude),
        ]:
          if not np.allclose(datasets[f.data_key][dim].values, values):
            raise ValueError(
                f'The {dim} of dataset {f.data_key} is not that of its grid.'
            )
      logging.info('Computing reference statistics of free run %s.', e.name)
      begin = time.time()
      reference = free_run_lib.reference_statistics(
          datasets, statistics, schedule
      )
      logging.info(
          'Computed reference statistics of free run %s in %.0f s.',
          e.name,
          time.time() - begin,
      )
      # Enough copies of the initial condition for `members` members, filling
      # every device of the batch axis.
      batch_devices = _mesh_shape(mesh).get('batch', 1)
      per_device = math.ceil(e.members / (self.ensemble_size * batch_devices))

      def chunk_data(first, count):
        timedelta = coordinates.TimeDelta(interval * np.arange(count + 1))
        inputs_spec, forcings_spec = rollout_specs(
            timedelta, model.inputs_spec, model.forcings_spec, {}, datasets
        )
        chunk_start = schedule.start + first * interval
        chunk_end = chunk_start + count * interval
        specs = (inputs_spec, forcings_spec) if first == 0 else (forcings_spec,)
        # The chunk's only sample starts at `chunk_start`: the only time of
        # the slice from which the whole chunk is in it. It is loaded once,
        # without a batch dimension, and copied to the members on device.
        (sample,) = list(
            loader.build_eval_inputs(
                *specs,
                dataset_time_slice=(str(chunk_start), str(chunk_end)),
                batch_size_per_device=None,
                time_sample_offset=interval,
                batch_count=1,
            )
        )
        return sample if first == 0 else (None, sample)

      return _FreeRunEvaluation(
          name=e.name,
          cadence=e.cadence,
          run=free_run_lib.FreeRun(
              model=model,
              unsharded_model=unsharded.model,
              mesh=mesh,
              ensemble_size=self.ensemble_size,
              batch_size=per_device * batch_devices,
              members=e.members,
              seed=e.seed,
              queries=coords,
              statistics=statistics,
              schedule=schedule,
              reference=reference,
              chunk_data=chunk_data,
              matmul_precision=e.matmul_precision,
          ),
      )

    forcing_keys = set(model.forcings_spec)

    def evaluations():
      return [
          evaluation(
              e.name,
              e.cadence,
              e.timedelta(),
              {key: m.variables for key, m in e.metrics.items()},
              e,
              metrics=e.build(),
              loss=None,
          )
          for e in self.evals
      ] + [free_run_evaluation(e) for e in self.free_run_evals]

    loss_evaluation = None
    if self.evals:
      # As in terrax's `RolloutTrainer`, the loss is evaluated on the batches
      # of the most frequent evaluation, at its cadence.
      frequent = min(self.evals, key=lambda e: e.cadence)

      def loss_evaluation(stage):
        return evaluation(
            'loss',
            frequent.cadence,
            stage.timedelta,
            targets,
            frequent,
            metrics=None,
            loss=trainer.loss,
            pushforward=stage.pushforward,
        )

    calibrate = None
    if (calibration := self.calibration) is not None:

      def calibrate(skip_initialized: bool = False):
        calibration.calibrate(
            model,
            loader,
            datasets,
            targets,
            stages[0].timedelta,
            time_sample_offset,
            skip_initialized=skip_initialized,
        )

    init_from, warm_start = self.init_from, None
    if init_from is not None and init_from.is_warm_start:
      init = init_from
      init_from = None

      def warm_start() -> partial_init.Copied:
        return warm_start_model(model, init, calibrate)

    return Training(
        model=model,
        trainer=trainer,
        stages=stages,
        batches=batches,
        calibrate=calibrate,
        checkpoint_dir=os.path.join(self.experiment_dir, 'checkpoints'),
        log_every=self.log_every,
        checkpoint_every=self.checkpoint_every,
        keep_checkpoint_every=self.keep_checkpoint_every,
        init_from=init_from,
        warm_start=warm_start,
        evaluations=evaluations,
        loss_evaluation=loss_evaluation,
        savers=functools.partial(self._savers, options),
    )

  def _savers(self, options: Parallelism) -> _Savers:
    """Returns savers of metrics, and the saver logging to wandb if any."""
    # Only the first process saves metrics, as terrax's `RolloutTrainer` does.
    if jax.process_index() != 0:
      return [], None
    savers: list[metrics_lib.OnlineMetricsSaver] = [
        metrics_lib.JsonMetricsSaver(
            os.path.join(self.experiment_dir, 'metrics')
        )
    ]
    wandb_saver = None
    if self.wandb is not None:
      run = wandb.init(
          project=self.wandb.project,
          entity=self.wandb.entity,
          name=self.wandb.name,
          job_type='training',
          id=self._wandb_run_id(),
          resume='allow',
          config=dataclasses.asdict(self)
          | {
              'parallelism': dataclasses.asdict(options),
              'device_count': jax.device_count(),
          },
      )
      wandb_saver = metrics_lib.WandbMetricsSaver(run)
      savers.append(wandb_saver)
    return savers, wandb_saver

  def restore_moving_average(
      self, checkpoint_dir: str, step: int
  ) -> tuple[nnx.State, nnx.State]:
    """Returns the moving average and statistics of a checkpoint of this run.

    The checkpoint is restored as a resumed run restores one (`_restore`),
    into the training state of this config's model and optimizer and of the
    parameters it trains, built unsharded.

    Args:
      checkpoint_dir: Directory of the run's checkpoints.
      step: Step of the checkpoint.

    Returns:
      The moving average of parameters and the normalization statistics of
      the checkpoint, of the structure of those of this config's model.
    """
    model = self.model.build(
        parallelism.Mesh(), self.model_data.load(), nnx.Rngs(self.seed)
    )
    params = nnx.state(model, nnx.Param)
    trainable: nnx.filterlib.Filter = nnx.Param
    if self.trainable_parameters is not None:
      trainable = self.trainable_parameters.build(model)
    trained, _ = nnx.split_state(params, trainable, ...)
    state = training.TrainState(
        params,
        self.optimizer.build().init(trained),
        params,
        jnp.zeros((), jnp.int32),
    )
    statistics = nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)
    with ocp.CheckpointManager(
        checkpoint_dir, options=ocp.CheckpointManagerOptions(read_only=True)
    ) as checkpoints:
      if step not in checkpoints.all_steps():
        raise ValueError(
            f'{checkpoint_dir} has no checkpoint of step {step}; it has'
            f' {sorted(checkpoints.all_steps())}.'
        )
      state, statistics = _restore(checkpoints, step, state, statistics)
    return state.ema_params, statistics

  def _wandb_run_id(self) -> str:
    """Returns the id of the run's wandb run, saved in the experiment dir.

    The id is saved before the wandb run starts, so that a run stopped at any
    point resumes the same wandb run.
    """
    path = epath.Path(self.experiment_dir) / 'wandb_run_id'
    if path.exists():
      return path.read_text().strip()
    # wandb's own ids are 8 lowercase letters and digits.
    run_id = uuid.uuid4().hex[:8]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run_id)
    return run_id

  def run(self, options: Parallelism | None = None) -> training.TrainState:
    """Trains the model, returning the training state after the last step.

    Writes this config to `config.yaml` in the experiment directory, replacing
    the config of an earlier run there.

    Args:
      options: Sharding and rematerialization on the devices of this launch,
        see `build`.
    """
    experiment_dir = epath.Path(self.experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / 'config.yaml').write_text(
        yaml.safe_dump(dataclasses.asdict(self), sort_keys=False)
    )
    return self.build(options).run()


def rollout_specs(
    timedelta: coordinates.TimeDelta,
    model_inputs_spec: Mapping[str, Mapping[str, object]],
    model_forcings_spec: Mapping[str, Mapping[str, object]],
    targets: Mapping[str, Sequence[str]],
    datasets: Mapping[str, xarray.Dataset],
) -> tuple[Specs, Specs]:
  """Returns the data-loader specs of inputs and forcings of rollouts.

  Inputs are the model's inputs at the first timedelta, for the datasets it
  reads that are in `datasets`, and the targets at every timedelta. Forcings
  are the model's forcings at every timedelta. Coordinates of variables are
  those in `datasets`.

  Args:
    timedelta: Initial time and target times of rollouts.
    model_inputs_spec: The model's `inputs_spec`.
    model_forcings_spec: The model's `forcings_spec`.
    targets: Names of target variables, by data key.
    datasets: Datasets by data key.
  """
  initial = coordinates.TimeDelta(timedelta.deltas[:1])
  inputs = {}
  for key, spec in model_inputs_spec.items():
    if key in datasets:
      inputs[key] = ([k for k in spec if k != 'time'], initial)
  for key, names in targets.items():
    initial_names = inputs.get(key, ([], None))[0]
    inputs[key] = (list(dict.fromkeys([*initial_names, *names])), timedelta)
  forcings = {
      key: ([k for k in spec if k != 'time'], timedelta)
      for key, spec in model_forcings_spec.items()
  }

  def timed(variables):
    specs = {}
    for key, (names, td) in variables.items():
      if key not in datasets:
        raise ValueError(f'No dataset {key!r} in data.datasets.')
      specs[key] = {
          name: cx.coords.compose(td, _coordinate(datasets[key], name))
          for name in names
      } | {'time': td}
    return specs

  return timed(inputs), timed(forcings)


Batches = Callable[
    [coordinates.TimeDelta],
    Iterator[tuple[training.Datasets, training.Datasets]],
]

_Savers = tuple[
    Sequence[metrics_lib.OnlineMetricsSaver],
    metrics_lib.WandbMetricsSaver | None,
]


# Key of the names of the trainable parameters in the metadata of checkpoints.
_TRAINABLE_PARAMETERS_KEY = 'trainable_parameters'


def check_trainable_parameters(
    metadata: Mapping[str, Any] | None,
    trainable_names: Sequence[str],
    parameter_names: Sequence[str],
) -> None:
  """Checks that a checkpoint trained the parameters a run trains.

  A checkpoint's optimizer state is of the parameters it trained, so it cannot
  be restored into training of others, even of as many parameters of the same
  shapes. Checkpoints record the names of their trainable parameters in their
  metadata; those of runs from before parameters could be frozen record none,
  and trained all parameters.

  Args:
    metadata: Custom metadata of the checkpoint, if any.
    trainable_names: Names of the parameters the run trains.
    parameter_names: Names of all parameters of the model.

  Raises:
    ValueError: If the checkpoint trained other parameters.
  """
  saved = (metadata or {}).get(_TRAINABLE_PARAMETERS_KEY, parameter_names)
  if set(saved) != set(trainable_names):
    raise ValueError(
        'The checkpoint being resumed trained other parameters than this run,'
        ' so its optimizer state cannot be restored. Trained only by the'
        f' checkpoint: {sorted(set(saved) - set(trainable_names))}; only by'
        f' this run: {sorted(set(trainable_names) - set(saved))}. To train'
        ' other parameters, start a new experiment directory.'
    )


def _no_savers() -> _Savers:
  return [], None


@dataclasses.dataclass
class _Evaluation:
  """An evaluation of rollouts during training.

  Attributes:
    name: Name of the evaluation.
    cadence: Interval in steps between evaluations.
    metrics: Evaluator of metrics, if any.
    loss: Evaluator of a loss, if any.
    step_fn: Function aggregating metrics and loss of a batch, see
      `training.Trainer.eval_step_fn`.
    train_data: Batches of samples of the training data.
    eval_data: Batches of samples of the evaluation data.
  """

  name: str
  cadence: int
  metrics: evaluators.NestedEvaluators | None
  loss: training.LossEvaluator | None
  step_fn: training.EvalStepFn
  train_data: Iterable[tuple[training.Datasets, training.Datasets]]
  eval_data: Iterable[tuple[training.Datasets, training.Datasets]]

  def is_due(self, step: int) -> bool:
    """Returns whether the state after `step` training steps is evaluated."""
    return (step + 1) % self.cadence == 0 or step == 0

  def _values(self, params: nnx.State, data) -> dict[str, float]:
    # `step_fn` aggregates the metrics, if any, and then the loss, if any.
    aggregations = list(
        functools.reduce(
            terrax_trainer._combine_agg_states,  # pylint: disable=protected-access
            (
                self.step_fn(params, batch, inputs, forcings)
                for batch, (inputs, forcings) in enumerate(data)
            ),
        )
    )
    values = {}
    if self.metrics is not None:
      agg = aggregations.pop(0)
      values |= metrics_lib.metric_values(self.name, self.metrics, agg)
    if self.loss is not None:
      agg = aggregations.pop(0)
      values |= metrics_lib.loss_values(self.name, self.loss, agg)
    return values

  def evaluate(
      self, state: training.TrainState
  ) -> metrics_lib.OnlineEvalMetrics:
    """Returns metrics of the parameters and moving average of `state`."""
    begin = time.time()
    logging.info('Evaluating %s.', self.name)
    return metrics_lib.OnlineEvalMetrics(
        train=self._values(state.params, self.train_data),
        eval=self._values(state.params, self.eval_data),
        eval_ema=self._values(state.ema_params, self.eval_data),
        seconds_per_evaluation=time.time() - begin,
    )


@dataclasses.dataclass
class _FreeRunEvaluation:
  """A free run of the moving average of parameters during training.

  Attributes:
    name: Name of the evaluation.
    cadence: Interval in steps between free runs.
    run: The free run.
  """

  name: str
  cadence: int
  run: free_run_lib.FreeRun

  def is_due(self, step: int) -> bool:
    """Returns whether the state after `step` training steps is evaluated."""
    return step % self.cadence == 0

  def evaluate(
      self, state: training.TrainState
  ) -> metrics_lib.OnlineEvalMetrics:
    """Returns metrics of a free run of the moving average of `state`."""
    begin = time.time()
    logging.info('Evaluating free run %s.', self.name)
    _, accumulator, _ = self.run.run(state.ema_params)
    values = free_run_lib.metric_values(
        self.name,
        accumulator,
        self.run.members,
        self.run.reference,
        self.run.schedule,
        self.run.statistics,
    )
    seconds = time.time() - begin
    values[f'{self.name}.seconds_per_evaluation'] = seconds
    logging.info('Free run %s: %s', self.name, values)
    return metrics_lib.OnlineEvalMetrics(
        eval_ema=values, seconds_per_evaluation=seconds
    )


@dataclasses.dataclass(frozen=True)
class Training:
  """A run of training, through stages and resuming from a checkpoint if any.

  A stage resumed partway draws batches from the start of its sample order,
  as terrax's `RolloutTrainer` does.

  Attributes:
    model: The model, whose parameters are the initial ones. Its
      normalization statistics are set by calibration or from a checkpoint.
    trainer: Trainer of the model's parameters.
    stages: Stages of training, run in order.
    batches: Returns batches of inputs and forcings of rollouts over a stage's
      timedelta.
    calibrate: Sets the model's normalization statistics before the first
      step, unless resuming. Needed if the model has `StreamNorm` modules.
      Called with `skip_initialized=True`, it sets only those of `StreamNorm`
      modules without statistics, see `CalibrationConfig.calibrate`.
    checkpoint_dir: Directory of checkpoints of the training state and the
      normalization statistics.
    log_every: Interval in steps between logs of the loss.
    checkpoint_every: Interval in steps between checkpoints. A checkpoint is
      also saved after the last step.
    keep_checkpoint_every: Interval in steps between checkpoints kept besides
      the two latest, if any.
    init_from: Checkpoint of another run that a run without checkpoints of
      its own continues, if any, see `InitConfig`.
    warm_start: Sets the model's parameters and normalization statistics
      from a checkpoint of another run, for a run without checkpoints of its
      own, which then starts at step 0 with a new optimizer state, if any. See
      `InitConfig.reset_optimizer_state` and `warm_start_model`. Only without
      `init_from`.
    evaluations: Returns the evaluations of the training state during every
      stage. Called once the model's normalization statistics are set, which
      the evaluations hold.
    loss_evaluation: Returns the evaluation of the loss of a stage's
      rollouts, with its pushforward, run alongside `evaluations`, if any.
    savers: Returns savers of the metrics of evaluations, and the saver
      logging losses to wandb if any. Called once at the start of the run.
  """

  model: model_lib.Model
  trainer: training.Trainer
  stages: Sequence[Stage]
  batches: Batches
  calibrate: Callable[..., None] | None
  checkpoint_dir: str
  log_every: int
  checkpoint_every: int
  keep_checkpoint_every: int | None = None
  init_from: InitConfig | None = None
  warm_start: Callable[[], partial_init.Copied] | None = None
  evaluations: Callable[[], Sequence[_Evaluation | _FreeRunEvaluation]] = list
  loss_evaluation: Callable[[Stage], _Evaluation] | None = None
  savers: Callable[[], _Savers] = _no_savers

  def statistics(self) -> nnx.State:
    """Returns the normalization statistics of the model."""
    return nnx.state(self.model, nnx_adapter.NORMALIZATION_STATISTICS)

  def _start(self) -> None:
    """Prepares the model for a run that does not resume."""
    if self.calibrate is not None:
      logging.info('Collecting normalization statistics.')
      self.calibrate()
    elif module_utils.retrieve_subclass_modules(
        self.model, transforms.StreamNorm
    ):
      raise ValueError(
          'The model has StreamNorm modules, whose statistics need a'
          ' calibration config.'
      )

  def free_runs(self) -> dict[str, float]:
    """Returns the metrics of the free runs of the initial parameters.

    Calibrates the model, if needed, and runs every free run evaluation once,
    without training, checkpoints or savers.
    """
    self._start()
    state = self.trainer.init(self.model)
    free_runs = [
        e for e in self.evaluations() if isinstance(e, _FreeRunEvaluation)
    ]
    if not free_runs:
      raise ValueError('The config has no free_run_evals.')
    return terrax_trainer._merge_online_metrics(  # pylint: disable=protected-access
        [e.evaluate(state) for e in free_runs]
    ).eval_ema

  def run(self) -> training.TrainState:
    """Returns the training state after the last step.

    As in terrax's `RolloutTrainer`, an evaluation evaluates the state after
    `step` training steps if its cadence divides `step + 1`, as well as the
    state before the first step of a run that does not resume and the state
    after the last step, and its metrics are saved under `step`. A free run
    evaluates the state after `step` steps if its cadence divides `step`,
    see `FreeRunEvalConfig`. With the
    metrics of the evaluations at their most frequent cadence is saved the
    mean duration of the training steps since the last such evaluation.
    """
    savers, wandb_saver = self.savers()
    try:
      return self._run(savers, wandb_saver)
    finally:
      if wandb_saver is not None:
        wandb_saver.finish()

  def _run(
      self,
      savers: Sequence[metrics_lib.OnlineMetricsSaver],
      wandb_saver: metrics_lib.WandbMetricsSaver | None,
  ) -> training.TrainState:
    state = self.trainer.init(self.model)
    trainable_names = self.trainer.trainable_parameter_names(self.model)
    total_steps = sum(stage.steps for stage in self.stages)
    with ocp.CheckpointManager(
        self.checkpoint_dir,
        options=ocp.CheckpointManagerOptions(
            max_to_keep=2, keep_period=self.keep_checkpoint_every
        ),
    ) as checkpoints:
      start = checkpoints.latest_step() or 0
      if start:
        logging.info('Resuming from the checkpoint of step %d.', start)
        check_trainable_parameters(
            checkpoints.metadata(start).custom_metadata,
            trainable_names,
            parameter_names=training.parameter_names(self.model),
        )
        state, statistics = _restore(
            checkpoints, start, state, self.statistics()
        )
        nnx.update(self.model, statistics)
      elif self.init_from is not None:
        start = self.init_from.step
        logging.info(
            'Starting from the checkpoint of step %d in %s.',
            start,
            self.init_from.checkpoint_dir,
        )
        with ocp.CheckpointManager(
            self.init_from.checkpoint_dir,
            options=ocp.CheckpointManagerOptions(read_only=True),
        ) as source:
          # Its optimizer state is of the parameters it trained.
          check_trainable_parameters(
              source.metadata(start).custom_metadata,
              trainable_names,
              parameter_names=training.parameter_names(self.model),
          )
          state, statistics = _restore(source, start, state, self.statistics())
        nnx.update(self.model, statistics)
      elif self.warm_start is not None:
        self.warm_start()
        state = self.trainer.init(self.model)
      else:
        self._start()
      if start >= total_steps:
        return state

      def save_checkpoint(step):
        leaves = jax.tree.leaves((state, self.statistics()))
        checkpoints.save(
            step,
            args=ocp.args.StandardSave(leaves),
            custom_metadata={_TRAINABLE_PARAMETERS_KEY: trainable_names},
        )

      def evaluate(step, evaluations):
        nonlocal train_seconds, train_steps
        if not evaluations:
          return
        metrics = terrax_trainer._merge_online_metrics(  # pylint: disable=protected-access
            [e.evaluate(state) for e in evaluations]
        )
        cadence = min(e.cadence for e in evaluations)
        if train_steps and cadence == min_cadence:
          metrics.seconds_per_train_step = train_seconds / train_steps
          train_seconds, train_steps = 0.0, 0
        for saver in savers:
          saver.save(step, metrics)

      evaluations = list(self.evaluations())
      train_seconds, train_steps = 0.0, 0
      stage_start = 0
      stage_evaluations = evaluations
      for stage in self.stages:
        stage_end = stage_start + stage.steps
        if start < stage_end:
          logging.info(
              'Stage of steps %d to %d: data to lead %s, pushforward %s.',
              stage_start,
              stage_end - 1,
              stage.timedelta.deltas[-1],
              stage.pushforward,
          )
          stage_evaluations = list(evaluations)
          if self.loss_evaluation is not None:
            stage_evaluations.insert(0, self.loss_evaluation(stage))
          min_cadence = min((e.cadence for e in stage_evaluations), default=0)
          batches = self.batches(stage.timedelta)
          # Training steps by pushforward: none and the ramp's current one.
          train_step_fns = {}
          for step in range(max(start, stage_start), stage_end):
            # `state` is the state after `step` training steps.
            if due := [e for e in stage_evaluations if e.is_due(step)]:
              # Waits for the training steps being timed to finish.
              begin = time.time()
              state = jax.block_until_ready(state)
              train_seconds += time.time() - begin
              evaluate(step, due)
            # Checkpoints follow evaluations, so a run resumed from one has
            # evaluated its step.
            if step > start and step % self.checkpoint_every == 0:
              save_checkpoint(step)
            pushforward = stage.step_pushforward(
                step, step - stage_start, self.trainer.random_process_rng_seed
            )
            key = int(pushforward // np.timedelta64(1, 's'))
            if key not in train_step_fns:
              # Each pushforward compiles a training step, on data cut to the
              # pushforward and the rollout. A ramp's earlier ones are dropped.
              logging.info('Pushforward %s from step %d.', pushforward, step)
              train_step_fns = {
                  k: v for k, v in train_step_fns.items() if not k
              }
              train_step_fns[key] = self.trainer.train_step_fn(
                  self.model,
                  pushforward,
                  data_end=None
                  if pushforward == stage.pushforward
                  else pushforward + stage.rollout,
              )
            train_step = train_step_fns[key]
            begin = time.time()
            inputs, forcings = next(batches)
            state, loss, grad_norm = train_step(state, step, inputs, forcings)
            train_seconds += time.time() - begin
            train_steps += 1
            if (step + 1) % self.log_every == 0 or step + 1 == total_steps:
              # Converting the values waits for the step to finish.
              values = {
                  'loss': float(loss),
                  'grad_norm': float(grad_norm),
                  'skipped_steps': int(state.skipped_steps),
                  'pushforward_hours': float(
                      pushforward / np.timedelta64(1, 'h')
                  ),
              }
              logging.info(
                  'step %d loss %.6g grad_norm %.6g skipped_steps %d'
                  ' pushforward_hours %g',
                  step,
                  *values.values(),
              )
              if wandb_saver is not None:
                wandb_saver.log_train(step + 1, values)
        stage_start = stage_end
      state = jax.block_until_ready(state)
      train_seconds, train_steps = 0.0, 0
      evaluate(total_steps, stage_evaluations)
      save_checkpoint(total_steps)
      checkpoints.wait_until_finished()
    return state


def _restore(
    checkpoints: ocp.CheckpointManager,
    step: int,
    state: training.TrainState,
    statistics: nnx.State,
) -> tuple[training.TrainState, nnx.State]:
  """Returns the training state and statistics of checkpoint `step`.

  Checkpoints hold the leaves of the training state and of the normalization
  statistics, restored into the structure of `state` and `statistics`.
  Checkpoints from before `TrainState.skipped_steps` restore with none
  skipped.

  Args:
    checkpoints: Manager of the checkpoints.
    step: Step of the checkpoint.
    state: Training state of the structure and shardings to restore.
    statistics: Normalization statistics of the structure and shardings to
      restore.
  """
  path = epath.Path(checkpoints.directory) / str(step) / 'default'
  metadata = ocp.StandardCheckpointer().metadata(path).item_metadata
  if metadata is None:
    raise ValueError(f'The checkpoint {path} has no metadata of its arrays.')
  saved = len(metadata.tree)
  current = (state, statistics)
  without_skipped = (
      (state.params, state.opt_state, state.ema_params),
      statistics,
  )
  for tree in (current, without_skipped):
    template = jax.tree.leaves(tree)
    if len(template) == saved:
      leaves = checkpoints.restore(
          step, args=ocp.args.StandardRestore(template)
      )
      restored, statistics = jax.tree.unflatten(
          jax.tree.structure(tree), leaves
      )
      if tree is without_skipped:
        params, opt_state, ema_params = restored
        restored = training.TrainState(
            params, opt_state, ema_params, state.skipped_steps
        )
      return restored, statistics
  raise ValueError(
      f'The checkpoint {path} has {saved} arrays, which do not match the'
      f' {len(jax.tree.leaves(current))} of the training state and'
      ' normalization statistics.'
  )


def _flat_values(state: nnx.State) -> dict[str, object]:
  """Returns the values of the variables of `state`, by name."""
  return {
      training.variable_name(path): variable.get_value()
      for path, variable in nnx.to_flat_state(state)
  }


def warm_start_model(
    model: model_lib.Model,
    init: InitConfig,
    calibrate: Callable[..., None] | None,
) -> partial_init.Copied:
  """Sets the parameters and statistics of `model` from `init`'s checkpoint.

  See `InitConfig.reset_optimizer_state`: the checkpoint's moving average of
  parameters and its normalization statistics are copied into the variables
  of the same names of `model`, and calibration collects the statistics of
  `StreamNorm` modules that got none.

  Args:
    model: The model, whose variables are set in place.
    init: The checkpoint, with `reset_optimizer_state`.
    calibrate: Calibration of the model's statistics, see
      `Training.calibrate`, if any.

  Returns:
    The names of the parameters and statistics copied and left new.

  Raises:
    ValueError: If the variables of the checkpoint and of `model` do not
      match, see `partial_init.copy_matching`, if a pattern of
      `init.new_parameters` matches no variable of `model`, if `model` has new
      statistics but no calibration, or if calibration changes a copied
      statistic.
  """
  logging.info(
      'Warm start from the moving average of parameters of the checkpoint of'
      ' step %d in %s.',
      init.step,
      init.checkpoint_dir,
  )
  params, statistics = init.source_config().restore_moving_average(
      init.checkpoint_dir, init.step
  )
  patterns = init.new_parameters
  params, copied_params = partial_init.copy_matching(
      params, nnx.state(model, nnx.Param), patterns, 'parameter'
  )
  statistics, copied_statistics = partial_init.copy_matching(
      statistics,
      nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS),
      patterns,
      'normalization statistic',
  )
  new = [*copied_params.new, *copied_statistics.new]
  for pattern in patterns:
    if not any(partial_init.is_new(name, [pattern]) for name in new):
      raise ValueError(
          f'Pattern {pattern!r} of new_parameters matches no parameter or'
          ' normalization statistic of the model.'
      )
  nnx.update(model, params)
  nnx.update(model, statistics)
  logging.info(
      'Copied %d parameters and %d normalization statistics; %d parameters'
      ' and %d statistics are new, at their initial values: %s',
      len(copied_params.matched),
      len(copied_statistics.matched),
      len(copied_params.new),
      len(copied_statistics.new),
      new,
  )
  if copied_statistics.new:
    if calibrate is None:
      raise ValueError(
          'The model has new normalization statistics, which need a'
          ' calibration config.'
      )
    logging.info('Collecting the new normalization statistics.')
    copied = _flat_values(statistics)
    calibrate(skip_initialized=True)
    after = _flat_values(nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS))
    for name in copied_statistics.matched:
      for a, b in zip(
          jax.tree.leaves(copied[name]),
          jax.tree.leaves(after[name]),
          strict=True,
      ):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.tobytes() != b.tobytes():
          raise ValueError(
              f'Calibration changed the copied normalization statistic {name}.'
          )
  return partial_init.Copied(
      matched=sorted([*copied_params.matched, *copied_statistics.matched]),
      new=sorted(new),
  )


def apply_overrides(config: dict, overrides: Sequence[str]) -> dict:
  """Returns a copy of `config` with `overrides` applied in order.

  Args:
    config: Configuration as nested dicts and lists, as read from YAML.
    overrides: Overrides of the form KEY=VALUE, setting the entry at dotted path
      KEY to VALUE parsed as YAML. Integer parts of KEY index lists. Every part
      of KEY but the last must name an existing entry.
  """
  config = copy.deepcopy(config)
  for override in overrides:
    key, sep, value = override.partition('=')
    if not sep:
      raise ValueError(f'Override {override!r} is not of the form KEY=VALUE.')
    *parents, last = key.split('.')
    entry = config
    for part in parents:
      entry = entry[int(part) if isinstance(entry, list) else part]
    # Lists are indexed by integer parts, dicts by string parts.
    if isinstance(entry, list):
      entry[int(last)] = yaml.safe_load(value)
    else:
      entry[last] = yaml.safe_load(value)
  return config


def parallelism_from_flags() -> Parallelism:
  """Returns the sharding and rematerialization the launch flags describe."""
  parts = _REMAT_PARTS if 'all' in _REMAT.value else _REMAT.value
  policy: training.RematPolicy = 'remat'
  return Parallelism(
      z_shards=_Z_SHARDS.value,
      x_shards=_X_SHARDS.value,
      y_shards=_Y_SHARDS.value,
      field_partitions=yaml.safe_load(_FIELD_PARTITIONS.value),
      remat=training.RematConfig(
          **{f'{part}_policy': policy for part in parts}
      ),
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.train config.yaml'
        ' [--override KEY=VALUE ...] [--remat all] [--z_shards N ...]'
    )
  if _TRACEBACK_EVERY.value > 0:
    faulthandler.dump_traceback_later(_TRACEBACK_EVERY.value, repeat=True)
  with open(argv[1]) as f:
    config = yaml.safe_load(f)
  config = TrainConfig.from_dict(apply_overrides(config, _OVERRIDES.value))
  options = parallelism_from_flags()
  if _FREE_RUN_ONLY.value:
    logging.info(
        'Free runs on %d devices with %s.', jax.device_count(), options
    )
    for key, value in sorted(config.build(options).free_runs().items()):
      logging.info('%s: %s', key, value)
    return
  logging.info('Training on %d devices with %s.', jax.device_count(), options)
  config.run(options)


if __name__ == '__main__':
  app.run(main)
