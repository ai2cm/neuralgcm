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
from the latest checkpoint there if there is one. The two latest checkpoints
are preserved, and those every ``checkpoints.preserve_every`` steps if that is
set, for as long as runs in the experiment directory keep the same settings: a
run resumed with different settings deletes the checkpoints they do not
preserve, and warns which. A resumed stage draws batches from the start of its
sample order, as terrax's `RolloutTrainer` does.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import functools
import math
import os
import secrets
import time
import types
from typing import Any, Literal, final

from absl import app
from absl import flags
from absl import logging
import coordax as cx
import dacite
from flax import nnx
import jax
from neuralgcm.plus import checkpointing
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import reference_model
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


@dataclasses.dataclass(frozen=True)
class ReferenceSpecs:
  """Specs of the rollouts of a stage or evaluation of `RolloutTrainer`.

  Attributes:
    inputs_spec: Coordinates of the inputs and targets loaded, by data key.
    dynamic_inputs_spec: Coordinates of the dynamic inputs loaded, by data key.
    queries_spec: Queries of the target variables, by data key.
  """

  inputs_spec: Specs
  dynamic_inputs_spec: Specs
  queries_spec: data_specs.QueriesSpec


# File of the experiment directory holding the id of its wandb run.
WANDB_RUN_ID_FILE = 'wandb_run_id'

# Key of the config in the metadata of checkpoints of the reference model.
REFERENCE_CONFIG_METADATA_KEY = 'plus_train_config'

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


def target_coords(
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

  @property
  def sample_offset(self) -> np.timedelta64:
    """Interval between candidate initial times."""
    return timesteps_lib.parse_timedelta(self.time_sample_offset)

  @property
  def sample_time_slice(self) -> tuple[str, str] | None:
    """First and last initial times of training samples, if limited."""
    return self.time_slice.as_tuple() if self.time_slice else None

  def build_train_stage(
      self,
      *,
      steps: int,
      loss: evaluators.NestedEvaluators,
      mesh: parallelism.Mesh,
      eval_time_slice: tuple[str, str],
      random_process_rng_seed: int,
      specs: ReferenceSpecs,
  ) -> terrax_trainer.TrainStage:
    """Returns a stage of terrax's `RolloutTrainer` on these datasets.

    Args:
      steps: Number of optimizer steps.
      loss: Loss of rollouts.
      mesh: Mesh the batches are sharded over.
      eval_time_slice: Initial times of samples the loss is evaluated on.
      random_process_rng_seed: Seed of the keys of ensemble members.
      specs: Inputs, dynamic inputs and queries of rollouts.
    """
    return terrax_trainer.TrainStage(
        duration=steps,
        loss=loss,
        time_sample_offset=self.sample_offset,
        train_time_slice=self.sample_time_slice,
        eval_time_slice=eval_time_slice,
        batch_size_per_device=batch_size_per_device(self.batch_size, mesh),
        shuffle_buffer_size=self.shuffle_buffer_size,
        dataset_rng_seed=self.seed,
        random_process_rng_seed=random_process_rng_seed,
        inputs_spec=specs.inputs_spec,
        dynamic_inputs_spec=specs.dynamic_inputs_spec,
        queries_spec=specs.queries_spec,
    )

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

  def variable_names(self) -> list[str]:
    """Names of the target variables."""
    return list(self.variables)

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

  def target_variables(self) -> dict[str, list[str]]:
    """Names of the target variables, by data key."""
    return {key: t.variable_names() for key, t in self.targets.items()}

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
  ) -> transforms.Identity | transforms.NestedTransform:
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
  """Adam, with a constant or exponentially decaying learning rate.

  Parameters:
    learning_rate: Initial learning rate.
    b1: Decay rate of the moving average of gradients.
    b2: Decay rate of the moving average of squared gradients.
    eps: Term added to the denominator for numerical stability.
    decay: Decay of the learning rate, or unset for a constant one.
  """

  learning_rate: float = 5e-4
  b1: float = 0.9
  b2: float = 0.95
  eps: float = 1e-6
  decay: LearningRateDecayConfig | None = None

  def build(self) -> optax.GradientTransformation:
    learning_rate = self.learning_rate
    if self.decay is not None:
      learning_rate = self.decay.build(self.learning_rate)
    return optax.chain(
        optax.scale_by_adam(b1=self.b1, b2=self.b2, eps=self.eps),
        optax.scale_by_learning_rate(learning_rate),
    )


@dataclasses.dataclass(frozen=True)
class Stage:
  """A stage of training: `steps` optimizer steps on rollouts over `timedelta`.

  Attributes:
    steps: Number of optimizer steps.
    timedelta: Initial time and target times of rollouts.
  """

  steps: int
  timedelta: coordinates.TimeDelta


@dataclasses.dataclass
class StageConfig:
  """A stage of training on rollouts of one length.

  Parameters:
    steps: Number of optimizer steps.
    rollout: Length of rollouts, a multiple of `target_interval`.
    target_interval: Interval between target times, a multiple of the model
      timestep. Defaults to `rollout`.
  """

  steps: int
  rollout: str
  target_interval: str | None = None

  def __post_init__(self):
    if self.steps < 1:
      raise ValueError(f'A stage needs at least one step, got {self.steps}.')
    self._timedelta()

  def _timedelta(self) -> coordinates.TimeDelta:
    """Returns the initial time and target times of rollouts."""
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
    return coordinates.TimeDelta(interval * np.arange(int(count) + 1))

  def build(self) -> Stage:
    return Stage(self.steps, self._timedelta())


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
    """
    inputs_spec, forcings_spec = rollout_specs(
        timedelta, model.inputs_spec, model.forcings_spec, targets, datasets
    )
    stage = terrax_trainer.TrainStage(
        duration=0,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=forcings_spec,
        queries_spec=_queries_spec(target_coords(datasets, targets)),
        # Calibration evaluates no loss; terrax's annotation omits `None`.
        loss=None,  # pyrefly: ignore[bad-argument-type]
        time_sample_offset=time_sample_offset,
        train_time_slice=None,
        eval_time_slice=None,
    )
    self.build_calibrator()(
        terrax_model.TerraxModel(model),
        loader,
        terrax_trainer.TrainSchedule([stage]),
    )

  def build_calibrator(self) -> model_calibrators.CollectNormalizationStats:
    """Returns terrax's calibrator, on samples of the first stage."""
    start, end = self.time_slice.as_tuple()
    return model_calibrators.CollectNormalizationStats(
        train_stage_idx=0,
        rng_seed=self.seed,
        time_start=start,
        time_end=end,
        batch_count=self.batch_count,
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


def batch_size_per_device(
    batch_size: int, mesh: parallelism.Mesh | None
) -> int:
  """Returns the share of `batch_size` samples of each device of a batch axis.

  Args:
    batch_size: Number of samples in a batch, over all devices.
    mesh: Mesh whose `batch` axis shards batches, if any.
  """
  spmd_mesh = mesh.spmd_mesh if mesh is not None else None
  shape = spmd_mesh.shape if spmd_mesh is not None else {}
  devices = shape.get('batch', 1)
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

  def targets(self) -> dict[str, list[str]]:
    """Names of the evaluated variables, by data key."""
    return {key: m.variables for key, m in self.metrics.items()}

  @property
  def sample_time_slice(self) -> tuple[str, str]:
    """First and last initial times of evaluation samples."""
    return self.time_slice.as_tuple()

  def build_schema(
      self,
      *,
      mesh: parallelism.Mesh,
      time_sample_offset: np.timedelta64,
      train_time_slice: tuple[str, str] | None,
      specs: ReferenceSpecs,
  ) -> terrax_trainer.EvalSchema:
    """Returns the evaluation of terrax's `RolloutTrainer`.

    Args:
      mesh: Mesh the batches are sharded over.
      time_sample_offset: Interval between candidate initial times.
      train_time_slice: Initial times of training samples, if limited.
      specs: Inputs, dynamic inputs and queries of rollouts.
    """
    return terrax_trainer.EvalSchema(
        cadence=self.cadence,
        metrics_evaluator=self.build(),
        batch_size_per_device=batch_size_per_device(self.batch_size, mesh),
        num_batches=self.batches,
        time_sample_offset=time_sample_offset,
        train_time_slice=train_time_slice,
        eval_time_slice=self.sample_time_slice,
        name=self.name,
        inputs_spec=specs.inputs_spec,
        dynamic_inputs_spec=specs.dynamic_inputs_spec,
        queries_spec=specs.queries_spec,
    )


@dataclasses.dataclass
class WandbConfig:
  """A wandb run that losses and evaluations are logged to.

  Parameters:
    project: Project of the run.
    entity: Entity of the run, or the default entity of the API key if unset.
    name: Name of the run, or a generated name if unset.
  """

  project: str
  entity: str | None = None
  name: str | None = None


@dataclasses.dataclass
class CheckpointConfig:
  """Configuration of when checkpoints are saved, and which are preserved.

  A run resumed with different values deletes the checkpoints those values
  do not preserve.

  Parameters:
    save_every: Interval in steps between checkpoints. A checkpoint is also
      saved after the last step.
    preserve_every: Interval in steps between checkpoints preserved besides
      the two latest, a multiple of `save_every`, if any. If unset, only the
      two latest are preserved.
  """

  save_every: int = 1000
  preserve_every: int | None = None

  def __post_init__(self):
    if self.save_every < 1:
      raise ValueError(f'save_every must be positive, got {self.save_every}.')
    preserve = self.preserve_every
    if preserve is not None and (preserve < 1 or preserve % self.save_every):
      raise ValueError(
          'preserve_every must be a positive multiple of save_every'
          f' {self.save_every}, got {preserve}.'
      )

  def build(self) -> checkpointing.CheckpointSchedule:
    """Returns the schedule of checkpoints this config describes."""
    return checkpointing.CheckpointSchedule(
        save_every=self.save_every, preserve_every=self.preserve_every
    )

  def build_reference(
      self, *, total_steps: int, metadata: dict[str, Any]
  ) -> terrax_trainer.CheckpointConfig:
    """Returns the checkpoint options of terrax's `RolloutTrainer`.

    Besides its most recent checkpoints, the trainer keeps those every
    `preserve_every` steps, or that of the last step if it is unset, and
    those it saves at the end of every stage.

    Args:
      total_steps: Number of optimizer steps of all stages.
      metadata: Metadata saved with every checkpoint.
    """
    return terrax_trainer.CheckpointConfig(
        save_interval_steps=self.save_every,
        keep_every_n_steps=self.preserve_every or total_steps,
        # No fiddle config describes the model, which the YAML config builds.
        model_config_str='{}',
        metadata=metadata,
    )


@dataclasses.dataclass
class TrainConfig:
  """Configuration of training a model.

  Parameters:
    experiment_dir: Directory of checkpoints, of a copy of the config and of
      the id of the wandb run, which a run resumed there logs to.
    model: The model.
    model_data: Data the model is built from.
    data: Datasets of inputs, forcings and targets.
    loss: Loss of rollouts.
    stages: Stages of training, run in order.
    optimizer: Optimizer of the model's parameters.
    calibration: Collection of the model's normalization statistics. Needed
      for a model with `StreamNorm` modules, unless resuming.
    evals: Evaluations during training. Their metrics are saved as JSON in
      the `metrics` directory of the experiment directory.
    wandb: Run that losses and evaluations are also logged to, if any.
    ensemble_size: Number of ensemble members of each sample.
    ema_num_steps: Number of steps the moving average of parameters spans.
    seed: Seed of the model's initial parameters and ensemble keys.
    log_every: Interval in steps between logs of the loss.
    checkpoints: When checkpoints are saved, and which are preserved.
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
  calibration: CalibrationConfig | None = None
  evals: list[EvalConfig] = dataclasses.field(default_factory=list)
  wandb: WandbConfig | None = None
  ensemble_size: int = 2
  ema_num_steps: int = 100
  seed: int = 0
  log_every: int = 10
  checkpoints: CheckpointConfig = dataclasses.field(
      default_factory=CheckpointConfig
  )

  def __post_init__(self):
    if not self.stages:
      raise ValueError('Training needs at least one stage.')
    # CRPS estimates the spread of the ensemble from pairs of its members.
    if self.ensemble_size < 2:
      raise ValueError(
          f'ensemble_size must be at least 2, got {self.ensemble_size}.'
      )
    for name in ('ema_num_steps', 'log_every'):
      if getattr(self, name) < 1:
        raise ValueError(f'{name} must be positive, got {getattr(self, name)}.')
    if missing := sorted(set(self.loss.targets) - set(self.data.datasets)):
      raise ValueError(f'Loss targets {missing} have no dataset in data.')
    names = [e.name for e in self.evals]
    if len(set(names)) != len(names):
      raise ValueError(f'Evaluations must have unique names, got {names}.')
    for e in self.evals:
      if missing := sorted(set(e.metrics) - set(self.data.datasets)):
        raise ValueError(
            f'Metrics {missing} of evaluation {e.name} have no dataset in data.'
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
    coords = target_coords(datasets, targets)
    trainer = training.Trainer(
        optimizer=self.optimizer.build(),
        loss=self.loss.build(coords, model_data),
        queries_spec=_queries_spec(coords),
        ensemble_axis=cx.SizedAxis('ensemble', self.ensemble_size),
        ema_num_steps=self.ema_num_steps,
        random_process_rng_seed=self.seed,
        process_observations=self.loss.process_observations(mesh),
        mesh=mesh,
        remat=options.remat,
    )
    loader = data_loading.DataLoader(
        datasets, parallelism_mesh=mesh, loading_partition_schema='horizontal'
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
              model, evaluated, _queries_spec(target_coords(datasets, targets))
          ),
          train_data=data(self.data.time_slice),
          eval_data=data(samples.time_slice),
      )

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
      ]

    loss_evaluation = None
    if self.evals:
      # As in terrax's `RolloutTrainer`, the loss is evaluated on the batches
      # of the most frequent evaluation, at its cadence.
      frequent = min(self.evals, key=lambda e: e.cadence)

      def loss_evaluation(timedelta):
        return evaluation(
            'loss',
            frequent.cadence,
            timedelta,
            targets,
            frequent,
            metrics=None,
            loss=trainer.loss,
        )

    calibrate = None
    if (calibration := self.calibration) is not None:

      def calibrate():
        calibration.calibrate(
            model,
            loader,
            datasets,
            targets,
            stages[0].timedelta,
            time_sample_offset,
        )

    return Training(
        model=model,
        trainer=trainer,
        stages=stages,
        batches=batches,
        calibrate=calibrate,
        checkpoint_dir=os.path.join(self.experiment_dir, 'checkpoints'),
        log_every=self.log_every,
        checkpoint_schedule=self.checkpoints.build(),
        evaluations=evaluations,
        loss_evaluation=loss_evaluation,
        savers=functools.partial(self.savers_for, options),
    )

  def _wandb_run_id(self) -> str:
    """Returns the id of the wandb run of the experiment directory.

    The id is generated by the first run and saved in the experiment
    directory, so a run resumed there, as after a preemption, logs to the same
    wandb run.
    """
    path = os.path.join(self.experiment_dir, WANDB_RUN_ID_FILE)
    if os.path.exists(path):
      with open(path) as f:
        return f.read().strip()
    run_id = secrets.token_hex(4)
    os.makedirs(self.experiment_dir, exist_ok=True)
    with open(path, 'w') as f:
      f.write(run_id)
    return run_id

  def savers_for(self, options: Parallelism) -> _Savers:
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

  def run(self, options: Parallelism | None = None) -> training.TrainState:
    """Trains the model, returning the training state after the last step.

    Writes this config to `config.yaml` in the experiment directory, replacing
    the config of an earlier run there.

    Args:
      options: Sharding and rematerialization on the devices of this launch,
        see `build`.
    """
    self.save()
    return self.build(options).run()

  def save(self) -> None:
    """Writes this config to `config.yaml` in the experiment directory."""
    os.makedirs(self.experiment_dir, exist_ok=True)
    with open(os.path.join(self.experiment_dir, 'config.yaml'), 'w') as f:
      yaml.safe_dump(dataclasses.asdict(self), f, sort_keys=False)

  def build_reference_trainer(
      self,
      options: Parallelism | None = None,
      online_metrics_saver: metrics_lib.OnlineMetricsSaver | None = None,
  ) -> terrax_trainer.RolloutTrainer:
    """Returns terrax's trainer of the reference model of this config.

    The model is built by `reference_model.build`, see
    `neuralgcm.plus.reference_train` for how its training differs.

    Args:
      options: Sharding and rematerialization on the devices of this launch,
        see `build`.
      online_metrics_saver: Saver of the metrics of evaluations. Defaults to
        JSON files in the `metrics` directory of the experiment directory.
    """
    if not self.evals:
      raise ValueError(
          'Training the reference model needs an evaluation, on whose batches'
          ' the loss is evaluated.'
      )
    options = options or Parallelism()
    mesh = options.build(self.ensemble_size)
    model_data = self.model_data.load()
    model = reference_model.build(
        self.model, mesh, model_data, nnx.Rngs(self.seed)
    )
    datasets = self.data.open()
    targets = self.loss.target_variables()

    def specs(timedelta, targets: Mapping[str, Sequence[str]]):
      inputs_spec, dynamic_inputs_spec = rollout_specs(
          timedelta,
          model.inputs_spec,
          model.dynamic_inputs_spec,
          targets,
          datasets,
      )
      return ReferenceSpecs(
          inputs_spec=inputs_spec,
          dynamic_inputs_spec=dynamic_inputs_spec,
          queries_spec=_queries_spec(target_coords(datasets, targets)),
      )

    loss = self.loss.build(target_coords(datasets, targets), model_data)
    # As in `build`, the loss is evaluated on samples of the most frequent
    # evaluation.
    frequent = min(self.evals, key=lambda e: e.cadence)
    stages = [
        self.data.build_train_stage(
            steps=stage.steps,
            loss=loss,
            mesh=mesh,
            eval_time_slice=frequent.sample_time_slice,
            random_process_rng_seed=self.seed,
            specs=specs(stage.timedelta, targets),
        )
        for stage in (s.build() for s in self.stages)
    ]
    evals = [
        e.build_schema(
            mesh=mesh,
            time_sample_offset=self.data.sample_offset,
            train_time_slice=self.data.sample_time_slice,
            specs=specs(e.timedelta(), e.targets()),
        )
        for e in self.evals
    ]
    calibrators = None
    if self.calibration is not None:
      calibrators = [self.calibration.build_calibrator()]
    if online_metrics_saver is None:
      online_metrics_saver = metrics_lib.JsonMetricsSaver(
          os.path.join(self.experiment_dir, 'metrics')
      )
    return terrax_trainer.RolloutTrainer(
        experiment_dir=self.experiment_dir,
        model=model,
        data_loader=data_loading.DataLoader(
            datasets,
            parallelism_mesh=mesh,
            loading_partition_schema='horizontal',
        ),
        process_observations=self.loss.process_observations(mesh),
        calibration_modules=calibrators,
        train_schedule=terrax_trainer.TrainSchedule(stages),
        eval_schedule=terrax_trainer.EvalSchedule(evals),
        optimization_config=terrax_trainer.OptimizationConfig(
            optimizer=self.optimizer.build(),
            ema_num_steps=self.ema_num_steps,
        ),
        initial_checkpoint=terrax_trainer.InitialCheckpoint(),
        checkpoint_config=self.checkpoints.build_reference(
            total_steps=sum(stage.duration for stage in stages),
            metadata={REFERENCE_CONFIG_METADATA_KEY: dataclasses.asdict(self)},
        ),
        auto_restart_config=terrax_trainer.AutoRestartConfig(),
        remat_config=terrax_trainer.RematConfig(
            **dataclasses.asdict(options.remat)
        ),
        ensemble_axis=cx.SizedAxis('ensemble', self.ensemble_size),
        online_metrics_saver=online_metrics_saver,
    )

  def run_reference(self, options: Parallelism | None = None) -> None:
    """Trains the reference model, see `build_reference_trainer`.

    Writes this config to `config.yaml` in the experiment directory, and saves
    metrics as `run` does.

    Args:
      options: Sharding and rematerialization on the devices of this launch.
    """
    options = options or Parallelism()
    self.save()
    savers, wandb_saver = self.savers_for(options)
    try:
      self.build_reference_trainer(options, _FanOutSaver(savers)).run_training()
    finally:
      if wandb_saver is not None:
        wandb_saver.finish()


@final
@dataclasses.dataclass
class _FanOutSaver(metrics_lib.OnlineMetricsSaver):
  """Saves metrics with each of `savers`."""

  savers: Sequence[metrics_lib.OnlineMetricsSaver]

  def save(self, step, online_metrics):
    for saver in self.savers:
      saver.save(step, online_metrics)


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
    checkpoint_dir: Directory of checkpoints of the training state and the
      normalization statistics.
    log_every: Interval in steps between logs of the loss.
    checkpoint_schedule: Steps at which checkpoints are saved, and which are
      preserved. A checkpoint is also saved after the last step.
    evaluations: Returns the evaluations of the training state during every
      stage. Called once the model's normalization statistics are set, which
      the evaluations hold.
    loss_evaluation: Returns the evaluation of the loss of rollouts over a
      stage's timedelta, run alongside `evaluations`, if any.
    savers: Returns savers of the metrics of evaluations, and the saver
      logging losses to wandb if any. Called once at the start of the run.
  """

  model: model_lib.Model
  trainer: training.Trainer
  stages: Sequence[Stage]
  batches: Batches
  calibrate: Callable[[], None] | None
  checkpoint_dir: str
  log_every: int
  checkpoint_schedule: checkpointing.CheckpointSchedule
  evaluations: Callable[[], Sequence[_Evaluation]] = list
  loss_evaluation: Callable[[coordinates.TimeDelta], _Evaluation] | None = None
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

  def run(self) -> training.TrainState:
    """Returns the training state after the last step.

    As in terrax's `RolloutTrainer`, an evaluation evaluates the state after
    `step` training steps if its cadence divides `step + 1`, as well as the
    state before the first step of a run that does not resume and the state
    after the last step, and its metrics are saved under `step`. With the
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
    # Checkpoints hold the training state and the normalization statistics.
    treedef = jax.tree.structure((state, self.statistics()))
    total_steps = sum(stage.steps for stage in self.stages)
    schedule = self.checkpoint_schedule
    with schedule.manager(self.checkpoint_dir) as checkpoints:
      start = checkpoints.latest_step() or 0
      if start:
        logging.info('Resuming from the checkpoint of step %d.', start)
        if unpreserved := schedule.unpreserved(checkpoints.all_steps()):
          logging.warning(
              'The checkpoints of steps %s are not preserved by the current'
              ' checkpoint settings and will be deleted at the next save.',
              unpreserved,
          )
        leaves = checkpoints.restore(
            start,
            args=ocp.args.StandardRestore(
                jax.tree.leaves((state, self.statistics()))
            ),
        )
        state, statistics = jax.tree.unflatten(treedef, leaves)
        nnx.update(self.model, statistics)
      else:
        self._start()
      if start >= total_steps:
        return state

      def save_checkpoint(step, force=False):
        # Saves at the steps of the schedule only, unless forced.
        leaves = jax.tree.leaves((state, self.statistics()))
        checkpoints.save(step, args=ocp.args.StandardSave(leaves), force=force)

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
      train_step = self.trainer.train_step_fn(self.model)
      train_seconds, train_steps = 0.0, 0
      stage_start = 0
      stage_evaluations = evaluations
      for stage in self.stages:
        stage_end = stage_start + stage.steps
        if start < stage_end:
          stage_evaluations = list(evaluations)
          if self.loss_evaluation is not None:
            stage_evaluations.insert(0, self.loss_evaluation(stage.timedelta))
          min_cadence = min((e.cadence for e in stage_evaluations), default=0)
          batches = self.batches(stage.timedelta)
          for step in range(max(start, stage_start), stage_end):
            # `state` is the state after `step` training steps.
            if due := [
                e
                for e in stage_evaluations
                if (step + 1) % e.cadence == 0 or step == 0
            ]:
              # Waits for the training steps being timed to finish.
              begin = time.time()
              state = jax.block_until_ready(state)
              train_seconds += time.time() - begin
              evaluate(step, due)
            # Checkpoints follow evaluations, so a run resumed from one has
            # evaluated its step.
            if step > start:
              save_checkpoint(step)
            begin = time.time()
            inputs, forcings = next(batches)
            state, loss = train_step(state, step, inputs, forcings)
            train_seconds += time.time() - begin
            train_steps += 1
            if (step + 1) % self.log_every == 0 or step + 1 == total_steps:
              # Converting the loss waits for the step to finish.
              loss = float(loss)
              logging.info('step %d loss %.6g', step, loss)
              if wandb_saver is not None:
                wandb_saver.log_loss(step + 1, loss)
        stage_start = stage_end
      state = jax.block_until_ready(state)
      train_seconds, train_steps = 0.0, 0
      evaluate(total_steps, stage_evaluations)
      # The last step need not be one of the schedule's.
      save_checkpoint(total_steps, force=True)
      checkpoints.wait_until_finished()
    return state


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


def load_config(path: str) -> TrainConfig:
  """Returns the config of the YAML file at `path`, with `--override`s."""
  with open(path) as f:
    config = yaml.safe_load(f)
  return TrainConfig.from_dict(apply_overrides(config, _OVERRIDES.value))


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
  config = load_config(argv[1])
  options = parallelism_from_flags()
  logging.info('Training on %d devices with %s.', jax.device_count(), options)
  config.run(options)


if __name__ == '__main__':
  app.run(main)
