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
training checkpoints of the training state, the model's normalization
statistics and the model config to ``train_checkpoints/<step>`` in the
experiment directory, and resumes from the latest one there if there is one
(see `checkpointing` for their layout, and for runs from before that name,
which kept them in ``checkpoints``). A run resumed with a model config other
than the one its checkpoint records fails before loading any data; checkpoints
from before records are not checked. A checkpoint is saved
every ``checkpoints.save_every`` steps, at the end of every stage, and once
``checkpoints.save_after_seconds`` have passed since the latest one. The two
latest checkpoints are preserved, those at the ends of stages, and those every
``checkpoints.preserve_every`` steps if that is set, for as long as runs in the
experiment directory keep the same stages and settings: a run resumed with
different ones deletes the checkpoints they do not preserve, and warns of those
older than the two latest. A resumed stage draws batches from the start of its
sample order, as terrax's `RolloutTrainer` does. Set
``checkpoints.preserve_stage_ends`` to false for no checkpoints at the ends of
stages other than the last.

With each training checkpoint preserved for good, those at the ends of stages,
including the last step, and every ``checkpoints.preserve_every`` steps,
training also saves an inference checkpoint (see `inference_checkpoint`) of the
moving average of parameters to ``inference_checkpoints/<step>``. A run resumed
from such a checkpoint saves its inference checkpoint first if it is missing, as
after a stop on SIGTERM, which saves none. ``python -m
neuralgcm.plus.export_inference_checkpoint`` saves one from any training
checkpoint.

``checkpoints.best`` names criteria, each a logged metric of the configured
evaluations (``evals``) and whether lower or higher is better, by which the
best checkpoints of a run are kept. After each evaluation whose value of a
criterion's metric is the best so far in the run, the training and inference
checkpoints of that step replace those in ``best/<name>/train_checkpoint`` and
``best/<name>/inference_checkpoint`` of the experiment directory. Metrics of
the loss evaluation (``loss.*``) cannot be criteria: they are of the current
stage's rollouts, so not comparable between stages, whereas each configured
evaluation has its own fixed rollout. An evaluation with ``loss: true`` records
the training loss of its rollouts as ``<name>.loss.total``, a criterion like a
validation loss; to choose by the lead time of a stage, configure it with that
stage's rollout. This does not change which checkpoints are saved or preserved
by the other settings. A best training checkpoint is like any other:
``init_from.checkpoint`` can name it, and ``inference_checkpoint.load`` loads
the best inference checkpoint.

A run without training checkpoints of its own can start from a training
checkpoint of another run, named by its path in ``init_from.checkpoint`` (see
`InitFromConfig`): a warm start, either
continuing that run's training at its step or, with
``init_from.reset_optimizer_state``, starting at step 0 from its moving
average of parameters with a new optimizer state. A run with checkpoints of
its own resumes from them and ignores ``init_from``.

On SIGTERM, which cluster managers commonly send some time before they kill a
preempted job, training saves a checkpoint at its next step and exits with
status 143; a second SIGTERM ends it at once. A relaunch with the same
experiment directory then resumes from that checkpoint, rather than from the
latest scheduled one. This handling is for single-process training, in
which it replaces any handler of SIGTERM installed from Python. A
multi-process run initialized by `jax.distributed` keeps jax's preemption
notifier instead, which orbax's `PreemptionCheckpointingPolicy` follows.

``ai2/scripts/plus/train_demo.sh`` trains into the results directory of its
Beaker job and forwards SIGTERM to training, so that a job that Beaker resumes
after preemption resumes training from its latest checkpoint. That Beaker
keeps the results directory when it resumes a job is how ACE relies on it, not
tested here; that Beaker sends SIGTERM to a preempted job and leaves time for a
step and a save before killing it is also unverified.

Training stops with an error at a step whose loss, gradient or updated state is
not finite, before saving a checkpoint of a state that step updated, unless
``optimizer.skip_non_finite`` is set, which skips such steps. See `Training`.

Each checkpoint records the git commit of the code that saved it, and whether
that code had uncommitted changes, as ``git_commit`` and ``git_dirty`` in its
custom metadata (``CheckpointManager.metadata(step).custom_metadata``, or
`checkpointing.custom_metadata` of its path). A checkpoint restores only into
code with the same model and training state, so this is how to find the code
for an old checkpoint. It also records its step, as ``step``, so that a copy of
it in a directory of any name still says which step it is of, and the logged
values of the metrics of the evaluations of that step, if any, as ``metrics``.
Best checkpoints also record their criterion, its metric and mode, and the
value, as ``best``. Inference checkpoints saved by training record the same,
read by `inference_checkpoint.custom_metadata`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import functools
import math
import os
import re
import signal
import sys
import time
import types
from typing import Any, Literal

from absl import app
from absl import flags
from absl import logging
import coordax as cx
import dacite
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import checkpointing
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import provenance
from neuralgcm.plus import terrax_model
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import training
import numpy as np
import optax
import pandas as pd
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import field_utils
from terrax.core import module_utils
from terrax.core import normalizations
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

# Variable types of the normalization statistics `StreamNorm` modules collect
# during calibration; they are weights the rest of the time.
NORMALIZATION_STATISTICS = (
    normalizations.StreamingCounter,
    normalizations.StreamingValue,
)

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

# Splits under which metrics of evaluations are logged, see
# `_Evaluation.evaluate`.
_SPLITS = ('train', 'eval', 'eval_ema')
# Name of the evaluation of the loss, see `TrainConfig.build`.
_LOSS_EVALUATION = 'loss'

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


def _is_within(path: str, directory: str) -> bool:
  """Returns whether `path` is `directory` or in it, by their names."""
  path, directory = os.path.normpath(path), os.path.normpath(directory)
  return path == directory or path.startswith(directory.rstrip('/') + '/')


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
  """Adam, with a constant or exponentially decaying learning rate.

  Parameters:
    learning_rate: Initial learning rate.
    b1: Decay rate of the moving average of gradients.
    b2: Decay rate of the moving average of squared gradients.
    eps: Term added to the denominator for numerical stability.
    decay: Decay of the learning rate, or unset for a constant one.
    skip_non_finite: Whether a step whose loss or gradient global norm is not
      finite, or whose update makes a non-finite value in the parameters, the
      optimizer state or the moving average of parameters, is skipped: they
      all stay as they were (and with the optimizer state, the step count of
      the learning rate schedule). Skipped steps are counted and logged as
      `skipped_steps`. If unset, such a step stops training with a
      `NonFiniteLossError`, see `Training`.
  """

  learning_rate: float = 5e-4
  b1: float = 0.9
  b2: float = 0.95
  eps: float = 1e-6
  decay: LearningRateDecayConfig | None = None
  skip_non_finite: bool = False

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

  def metric_keys(self) -> list[str]:
    """Returns the keys of the metrics, `{metric}_P{level}_{lead}h/{variable}`."""
    return [
        f'{key}/{variable}'
        for _, _, _, key in self._metrics()
        for variable in self.variables
    ]

  def _metrics(self) -> list[tuple[str, int, int, str]]:
    """Returns the metric, level, lead time in hours and key of each metric.

    Keys are `{metric}_P{level}_{lead}h`, to which the evaluator appends the
    variable.
    """
    return [
        (metric, level, hours, f'{metric}_P{level}_{hours}h')
        for level in self.levels
        for hours in self.lead_times_in_hours
        for metric in self.metrics
    ]

  def build(self) -> evaluators.Evaluator:
    metric_types = {
        'rmse': deterministic_metrics.RMSE(),
        'crps': probabilistic_metrics.CRPS(),
    }
    metrics, getters, aggregators = {}, {}, {}
    for name, level, hours, key in self._metrics():
      lead_time = weighting.CoordinateMaskWeighting(
          coordinates.TimeDelta(np.array([np.timedelta64(hours, 'h')])),
          masked_value=1.0,
          unmasked_value=0.0,
      )
      metrics[key] = metric_types[name]
      getters[key] = transforms.Sel({'pressure': level})
      aggregators[key] = aggregation.Aggregator(
          dims_to_reduce=_LOSS_DIMS,
          weight_by=[weighting.GridAreaWeighting(), lead_time],
      )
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
  rollouts, as an evaluation named `loss`. Its values depend on the stage's
  rollout length; with `loss`, an evaluation records the same loss of its own
  rollouts, whose length is fixed, so its values are comparable over the run,
  as a validation loss.

  Parameters:
    name: Name of the evaluation, which prefixes the keys of its metrics.
    cadence: Interval in steps between evaluations.
    rollout: Length of rollouts, a multiple of `target_interval`.
    target_interval: Interval between target times, a multiple of the model
      timestep.
    time_slice: First and last initial times of evaluation samples.
    metrics: Metrics of each dataset, by data key.
    loss: Whether to also record the training loss (`TrainConfig.loss`) of
      the evaluation's rollouts, its total keyed `{name}.loss.total` and its
      terms as `metrics.loss_values` keys them with name `{name}.loss`.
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
  metrics: dict[str, EvalMetricsConfig] = dataclasses.field(
      default_factory=dict
  )
  loss: bool = False
  batches: int = 1
  batch_size: int = 1

  def __post_init__(self):
    if self.name == _LOSS_EVALUATION:
      raise ValueError('Evaluation name "loss" is the loss evaluation\'s.')
    if self.cadence < 1 or self.batches < 1 or self.batch_size < 1:
      raise ValueError('cadence, batches and batch_size must be positive.')
    if not self.metrics and not self.loss:
      raise ValueError(
          'An evaluation needs metrics of at least one dataset, or loss.'
      )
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

  def metric_keys(self) -> list[str]:
    """Returns the keys of the metrics, without the split they are logged in.

    These are `{name}.{data_key}.{metric}_P{level}_{lead}h/{variable}`, see
    `EvalMetricsConfig`, and with `loss`, `{name}.loss.total`.
    """
    keys = [
        f'{self.name}.{data_key}.{key}'
        for data_key, metrics in self.metrics.items()
        for key in metrics.metric_keys()
    ]
    return keys + ([f'{self.loss_name()}.total'] if self.loss else [])

  def loss_name(self) -> str:
    """Returns the name prefixing the keys of the loss's values, see `loss`."""
    return f'{self.name}.{_LOSS_EVALUATION}'

  def build(self) -> evaluators.NestedEvaluators | None:
    """Returns the evaluator of the metrics, or None without any."""
    if not self.metrics:
      return None
    return evaluators.NestedEvaluators(
        {key: m.build() for key, m in self.metrics.items()},
        default_evaluator=evaluators.Evaluator.empty(),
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


@dataclasses.dataclass(frozen=True)
class InitialCheckpoint:
  """A training checkpoint of another run that a new run starts from.

  See `InitFromConfig`, which builds it. Unlike terrax's `InitialCheckpoint`,
  it names one checkpoint by its path, and its step is the one the checkpoint
  records, read when the run is built.

  Attributes:
    path: Path of the training checkpoint.
    step: Step the run starts at: the checkpoint's own, or 0 with
      `reset_optimizer_state`.
    reset_optimizer_state: Whether the run starts at step 0 from the
      checkpoint's moving average of parameters with a new optimizer state,
      rather than continuing from the whole checkpoint at its step.
  """

  path: str
  step: int
  reset_optimizer_state: bool


@dataclasses.dataclass
class InitFromConfig:
  """A training checkpoint of another run that a new run starts from.

  This is a warm start, as terrax's `RolloutTrainer` does with its
  `InitialCheckpoint`. It applies only to a run without training checkpoints
  of its own: a run that has some, such as one restarted after preemption,
  resumes from its latest, ignoring this, so that it never goes back to the
  other run's checkpoint.

  The checkpoint's normalization statistics are always taken, so
  calibration is skipped. With `reset_optimizer_state` false, the run
  continues from the whole checkpoint as if resuming it: its parameters,
  moving average of parameters and optimizer state, at the step the
  checkpoint records, from which stages, learning rate schedules and
  evaluations continue. This needs an optimizer of the same state structure
  as the other run's, and a checkpoint saved since checkpoints record their
  step. With `reset_optimizer_state` true, the run starts at step 0 from the
  checkpoint's moving average of parameters, as both its parameters and
  their moving average, with the new optimizer state of the run's optimizer,
  which may differ from the other run's. That moving average is the one the
  run trains, evaluates and exports. terrax's differs: a bug updates its
  moving average once more with the latest parameters before it evaluates
  or saves it, so it counts them twice, and it resets to that value. The fix
  is https://github.com/neuralgcm/terrax/pull/204. Either way the run saves
  its own checkpoints, from its first step on, in its own experiment
  directory.

  The checkpoint is checked to be of the run's model: the model config it
  records must equal the run's, but for `remat`, as on resuming. Checkpoints
  without a record, of the flat layout of older runs (see `checkpointing`),
  are checked only to have arrays of the shapes of the run's.

  Parameters:
    checkpoint: Path of one training checkpoint, such as
      `<experiment_dir>/train_checkpoints/<step>` of the other run, or a copy
      of one in a directory of any name. It must not be in the run's own
      experiment directory.
    reset_optimizer_state: Whether to start at step 0 from the moving average
      of parameters with a new optimizer state, as above. False by default,
      as in terrax's `InitialCheckpoint`.
  """

  checkpoint: str
  # The default of terrax's `InitialCheckpoint`.
  reset_optimizer_state: bool = False

  def __post_init__(self):
    if not self.checkpoint:
      raise ValueError('init_from.checkpoint must not be empty.')

  def build(self, model: model_lib.ModelConfig) -> InitialCheckpoint:
    """Returns the checkpoint, checked to be of `model`.

    Raises:
      ValueError: If there is no checkpoint at the path, it records another
        model config, or the run continues from it and it records no step.
    """
    path = self.checkpoint
    record = checkpointing.model_config_record(path)
    if record is None:
      logging.warning(
          'The training checkpoint %s, which init_from names, records no'
          ' model config, so it is not compared with the model config.',
          path,
      )
    else:
      checkpointing.check_model_config(
          record,
          model,
          path,
          'Use the model config of the checkpoint init_from names.',
      )
    step = checkpointing.recorded_step(path)
    if best := checkpointing.custom_metadata(path).get(checkpointing.BEST):
      logging.info(
          'init_from names the best training checkpoint of its run by %s:'
          ' that of step %s, whose %s was %s.',
          best['criterion'],
          step,
          best['metric'],
          best['value'],
      )
    if self.reset_optimizer_state:
      return InitialCheckpoint(path, 0, reset_optimizer_state=True)
    if step is None:
      raise ValueError(
          f'The training checkpoint {path}, which init_from names, records no'
          ' step, as it was saved before checkpoints recorded theirs, so a'
          ' run cannot continue from it. Set init_from.reset_optimizer_state'
          ' to start at step 0 from its moving average of parameters.'
      )
    return InitialCheckpoint(path, step, reset_optimizer_state=False)


@dataclasses.dataclass
class BestCheckpointConfig:
  """A metric by which the best checkpoints of a run are kept.

  Parameters:
    metric: Key of the metric as it is logged: the split, `train`, `eval` or
      `eval_ema` (the evaluation samples with the moving average of
      parameters, which inference checkpoints hold), then `/` and the key of
      a metric of an evaluation, such as
      `eval_ema/<evaluation name>.<data key>.rmse_P500_24h/<variable>` (see
      `EvalMetricsConfig`), or `<split>/<evaluation name>.loss.total` for the
      training loss of an evaluation with `loss` set. It must be a metric of a
      configured evaluation (`TrainConfig.evals`), whose rollout is fixed, so
      that its values are comparable over the whole run. Metrics of the loss
      evaluation (`<split>/loss.*`) are not allowed: that loss is of the
      current stage's rollouts, so a stage of longer rollouts typically has a
      higher loss, not comparable with that of earlier stages. To choose by
      the loss at the lead time of a particular stage, configure an
      evaluation with that stage's rollout and `loss` set.
    mode: Whether lower (`min`) or higher (`max`) values are better.
  """

  metric: str
  mode: Literal['min', 'max']

  def __post_init__(self):
    if self.mode not in ('min', 'max'):
      raise ValueError(f'mode must be min or max, got {self.mode!r}.')

  def validate(self, name: str, logged: set[str]) -> None:
    """Raises ValueError if the metric is not among the `logged` keys.

    Args:
      name: Name of the best checkpoints.
      logged: Keys of the metrics of the configured evaluations.
    """
    _, _, key = self.metric.partition('/')
    if key.startswith(f'{_LOSS_EVALUATION}.'):
      raise ValueError(
          f'The metric {self.metric!r} of best checkpoints {name} is of the'
          ' loss evaluation, whose rollouts are those of the current stage,'
          ' so its values are not comparable between stages. Use a metric'
          ' of a configured evaluation, which has a fixed rollout, such as'
          ' <split>/<evaluation name>.loss.total of one with loss: true.'
          " Configure one with a stage's rollout to choose by that lead"
          ' time.'
      )
    if self.metric not in logged:
      raise ValueError(
          f'The metric {self.metric!r} of best checkpoints {name} is not'
          ' logged by the configured evaluations. Their metrics are keyed'
          f' <split>/<key>, the split one of {", ".join(_SPLITS)} and the'
          ' key one of EvalConfig.metric_keys, such as'
          f' {min(logged, default="none, without evaluations")}.'
      )

  def build(self, name: str) -> checkpointing.BestCriterion:
    """Returns the criterion named `name` this config describes."""
    return checkpointing.BestCriterion(name, self.metric, self.mode)


@dataclasses.dataclass
class CheckpointConfig:
  """Configuration of when checkpoints are saved, and which are preserved.

  A run resumed with different values deletes the checkpoints those values
  do not preserve.

  Parameters:
    save_every: Interval in steps between checkpoints. A checkpoint is also
      saved after the last step.
    save_after_seconds: Seconds after the latest checkpoint from which a
      checkpoint is also saved at the next step, or null to save by steps
      only. 1000 by default, the interval terrax's `RolloutTrainer` uses. A
      run without checkpoints then also saves one after its first step,
      where `RolloutTrainer` saves one before its first step. A resumed run
      saves one after its first step if its checkpoint is older than that, as
      `RolloutTrainer` does. These checkpoints are preserved like any other.
    preserve_every: Interval in steps between checkpoints preserved besides
      the two latest and those at the ends of stages, a multiple of
      `save_every`, if any.
    preserve_stage_ends: Whether a checkpoint is also saved at the end of
      every stage, and preserved. If false, stages before the last end
      without one unless `save_every` falls there.
    best: Criteria by which the best checkpoints are kept, by name, each a
      metric of a configured evaluation, see `BestCheckpointConfig`. After
      every evaluation giving a criterion's metric a value better than any
      before in the run, across all stages, the training and inference checkpoints of the step
      replace those in `best/<name>/train_checkpoint` and
      `best/<name>/inference_checkpoint` of the experiment directory, apart
      from the checkpoints saved by `save_every`, which this does not change.
      Their custom metadata records the criterion and the value, from which a
      resumed run takes the best value so far. Names are of letters, digits,
      `_` and `-`.
  """

  save_every: int = 1000
  # The interval terrax's `RolloutTrainer` uses.
  save_after_seconds: int | None = 1000
  preserve_every: int | None = None
  preserve_stage_ends: bool = True
  best: dict[str, BestCheckpointConfig] = dataclasses.field(
      default_factory=dict
  )

  def __post_init__(self):
    for name in self.best:
      if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
        raise ValueError(
            'Names of best checkpoints must be of letters, digits, _ and -,'
            f' got {name!r}.'
        )
    if self.save_every < 1:
      raise ValueError(f'save_every must be positive, got {self.save_every}.')
    seconds = self.save_after_seconds
    if seconds is not None and seconds < 1:
      raise ValueError(f'save_after_seconds must be positive, got {seconds}.')
    preserve = self.preserve_every
    if preserve is not None and (preserve < 1 or preserve % self.save_every):
      raise ValueError(
          'preserve_every must be a positive multiple of save_every'
          f' {self.save_every}, got {preserve}.'
      )

  def build(
      self, stage_ends: Sequence[int]
  ) -> checkpointing.CheckpointSchedule:
    """Returns the schedule of checkpoints this config describes.

    Args:
      stage_ends: Steps at which the stages of training end.
    """
    # The last step is saved either way, as the result of the run.
    ends = stage_ends if self.preserve_stage_ends else stage_ends[-1:]
    return checkpointing.CheckpointSchedule(
        save_every=self.save_every,
        save_after_seconds=self.save_after_seconds,
        preserve_every=self.preserve_every,
        boundaries=tuple(ends),
    )

  def best_criteria(self) -> list[checkpointing.BestCriterion]:
    """Returns the criteria by which the best checkpoints are kept."""
    return [best.build(name) for name, best in self.best.items()]

  def validate_best_metrics(self, logged: set[str]) -> None:
    """Raises ValueError if a metric of `best` is not a `logged` key."""
    for name, best in self.best.items():
      best.validate(name, logged)


@dataclasses.dataclass
class TrainConfig:
  """Configuration of training a model.

  Parameters:
    experiment_dir: Directory of training and inference checkpoints, metrics
      and a copy of the config.
    model: The model.
    model_data: Data the model is built from.
    data: Datasets of inputs, forcings and targets.
    loss: Loss of rollouts.
    stages: Stages of training, run in order.
    optimizer: Optimizer of the model's parameters.
    calibration: Collection of the model's normalization statistics. Needed
      for a model with `StreamNorm` modules, unless resuming or starting from
      `init_from`, whose checkpoint holds them.
    evals: Evaluations during training. Their metrics are saved as JSON in
      the `metrics` directory of the experiment directory.
    wandb: Run that losses and evaluations are also logged to, if any.
    ensemble_size: Number of ensemble members of each sample.
    ema_num_steps: Number of steps the moving average of parameters spans.
    seed: Seed of the model's initial parameters and ensemble keys.
    log_every: Interval in steps between logs of the loss, the global norm of
      its gradient and the number of skipped steps. Training takes fewer
      further steps than this after a step whose loss, gradient or updated
      state is not finite before it stops, see `Training`.
    checkpoints: When checkpoints are saved, and which are preserved.
    init_from: Training checkpoint of another run that the run starts from,
      if it has none of its own, see `InitFromConfig`.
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
  init_from: InitFromConfig | None = None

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
    if self.init_from is not None and _is_within(
        self.init_from.checkpoint, self.experiment_dir
    ):
      raise ValueError(
          f'init_from.checkpoint {self.init_from.checkpoint} is in the'
          f" run's own experiment_dir {self.experiment_dir}, whose"
          ' checkpoints a run resumes from without it.'
      )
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
    # Not the loss evaluation's keys, whose values depend on the stage.
    keys = [k for e in self.evals for k in e.metric_keys()]
    self.checkpoints.validate_best_metrics(
        {f'{split}/{k}' for split in _SPLITS for k in keys}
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
    checkpoint_dir = checkpointing.train_checkpoint_dir(self.experiment_dir)
    # Before anything is loaded, so that a mistaken config fails at once.
    checkpointing.check_latest_model_config(checkpoint_dir, self.model)
    initial_checkpoint = None
    if self.init_from is not None:
      if checkpointing.has_checkpoints(checkpoint_dir):
        logging.info(
            'The run resumes from its own training checkpoints in %s, so'
            ' init_from, which applies only to a run without any, is ignored.',
            checkpoint_dir,
        )
      else:
        initial_checkpoint = self.init_from.build(self.model)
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
        skip_non_finite=self.optimizer.skip_non_finite,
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
        loss_name: str,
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
        loss_name: Name prefixing the keys of the loss's values.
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
          loss_name=loss_name,
          step_fn=trainer.eval_step_fn(
              model, evaluated, _queries_spec(_target_coords(datasets, targets))
          ),
          train_data=data(self.data.time_slice),
          eval_data=data(samples.time_slice),
      )

    def evaluated_targets(e: EvalConfig) -> dict[str, list[str]]:
      """Returns the targets of the metrics of `e`, and of its loss if any."""
      names = {key: list(m.variables) for key, m in e.metrics.items()}
      for key, variables in (targets if e.loss else {}).items():
        names[key] = list(dict.fromkeys([*names.get(key, []), *variables]))
      return names

    def evaluations():
      return [
          evaluation(
              e.name,
              e.cadence,
              e.timedelta(),
              evaluated_targets(e),
              e,
              metrics=e.build(),
              loss=trainer.loss if e.loss else None,
              loss_name=e.loss_name(),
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
            _LOSS_EVALUATION,
            frequent.cadence,
            timedelta,
            targets,
            frequent,
            metrics=None,
            loss=trainer.loss,
            loss_name=_LOSS_EVALUATION,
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
        initial_checkpoint=initial_checkpoint,
        model_config=self.model,
        model_data=model_data,
        checkpoint_dir=checkpoint_dir,
        inference_checkpoint_dir=checkpointing.inference_checkpoint_dir(
            self.experiment_dir
        ),
        log_every=self.log_every,
        checkpoint_schedule=self.checkpoints.build(
            [int(end) for end in np.cumsum([s.steps for s in stages])]
        ),
        code_version=provenance.this_code_version(),
        best={
            checkpointing.best_checkpoint_dir(self.experiment_dir, c): c
            for c in self.checkpoints.best_criteria()
        },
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
    the config of an earlier run there, once `build` has checked it against
    the checkpoint the run resumes from.

    Args:
      options: Sharding and rematerialization on the devices of this launch,
        see `build`.
    """
    training_run = self.build(options)
    os.makedirs(self.experiment_dir, exist_ok=True)
    with open(os.path.join(self.experiment_dir, 'config.yaml'), 'w') as f:
      yaml.safe_dump(dataclasses.asdict(self), f, sort_keys=False)
    return training_run.run()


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
    loss_name: Name prefixing the keys of the loss's values, see
      `metrics.loss_values`.
    step_fn: Function aggregating metrics and loss of a batch, see
      `training.Trainer.eval_step_fn`.
    train_data: Batches of samples of the training data.
    eval_data: Batches of samples of the evaluation data.
  """

  name: str
  cadence: int
  metrics: evaluators.NestedEvaluators | None
  loss: training.LossEvaluator | None
  loss_name: str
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
      values |= metrics_lib.loss_values(self.loss_name, self.loss, agg)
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


class NonFiniteLossError(RuntimeError):
  """A training step's loss, gradient or update was not finite."""


@jax.jit
def _first_non_finite(first, step, loss, grad_norm, updated_finite):
  """Returns `first`, or this step's values if it is the first non-finite."""
  found = first[0] >= 0
  finite = jnp.isfinite(loss) & jnp.isfinite(grad_norm) & updated_finite
  keep = found | finite
  values = (jnp.asarray(step, jnp.int32), loss, grad_norm, updated_finite)
  return tuple(jnp.where(keep, f, v) for f, v in zip(first, values))


class _FiniteCheck:
  """Finds the first training step whose loss, gradient or update is not finite.

  Steps are recorded on the device without waiting for them, so that
  recording does not slow training; `check` waits for the steps recorded.
  """

  def __init__(self):
    self._first = (
        jnp.asarray(-1, jnp.int32),
        jnp.zeros(()),
        jnp.zeros(()),
        jnp.asarray(True),
    )

  def record(
      self,
      step: int,
      loss: jax.Array,
      grad_norm: jax.Array,
      updated_finite: jax.Array,
  ) -> None:
    """Records the values of training step `step`, see `Trainer.train_step_fn`."""
    self._first = _first_non_finite(
        self._first, step, loss, grad_norm, updated_finite
    )

  def check(self) -> None:
    """Raises `NonFiniteLossError` if a recorded step was not finite."""
    step, loss, grad_norm, updated_finite = self._first
    if int(step) >= 0:
      updated = 'finite' if bool(updated_finite) else 'not finite'
      raise NonFiniteLossError(
          f'Training step {int(step)} (counting from 0, so logged to wandb as'
          f' step {int(step) + 1}) has loss {float(loss)} and gradient global'
          f' norm {float(grad_norm)}, and the state its update makes'
          f' (parameters, optimizer state and moving average) is {updated}. No'
          ' checkpoint has been saved since that step. Set'
          ' optimizer.skip_non_finite to skip such steps instead.'
      )


@dataclasses.dataclass(frozen=True)
class Training:
  """A run of training, through stages and resuming from a checkpoint if any.

  A stage resumed partway draws batches from the start of its sample order,
  as terrax's `RolloutTrainer` does.

  Unless the trainer skips them, see `training.Trainer.skip_non_finite`, a
  step whose loss or gradient global norm is not finite, or whose update makes
  a non-finite value in the parameters, optimizer state or moving average,
  stops the run with a `NonFiniteLossError` naming the step, as the demo
  configuration stops `RolloutTrainer` on a NaN loss. Every step is checked, but training does not
  wait for each step to learn whether it was finite: it finds out where it
  already waits, which is when it logs the loss, before evaluations, before
  saving a checkpoint and after the last step. So the run takes fewer than
  `log_every` further steps before it stops, and never saves a checkpoint or
  evaluates a state that the step, or a later one, updated.

  A checkpoint of step `step` is saved after the evaluations of that step, and
  a run resumed from it starts by evaluating whatever is due at `step`. So no
  evaluation is skipped whichever step a checkpoint is of, and an evaluation
  already run before the checkpoint is run again on the same samples, replacing
  its saved metrics.

  On SIGTERM, the run stops at its next step, before that step's evaluations:
  it saves a checkpoint, waits for it to be written and raises
  `checkpointing.TrainingInterrupted`. After the last step it instead finishes,
  as a run resumed from a checkpoint of the last step evaluates nothing. A
  second SIGTERM goes to the handler from before the run, by default ending
  the process, so that a run that does not reach its next step can still be
  stopped. See `checkpointing.termination_requests` for the cases it covers.

  Inference checkpoints are saved with the training checkpoints preserved for
  good, see `checkpointing.CheckpointSchedule.preserves`, other than on
  SIGTERM. A run resumed from one of those saves its inference checkpoint first
  if missing.

  A run without checkpoints of its own starts from `initial_checkpoint` if
  set, see `InitFromConfig`, and saves its first checkpoint after its first
  step, as a run from scratch does.

  After the evaluations of a step, the training and inference checkpoints of
  the step replace the best checkpoints of each criterion of `best` whose
  metric they give a better value than any before in the run, see
  `checkpointing.replace_best`. A resumed run takes the best values so far
  from the checkpoints it kept, which may be of steps after the one it
  resumes from, and replaces them only by better values. Training
  checkpoints record the metrics of the evaluations of their step, if any,
  under `checkpointing.METRICS` in their custom metadata.

  Attributes:
    model: The model, whose parameters are the initial ones. Its
      normalization statistics are set by calibration or from a checkpoint.
    model_config: Config of the model, recorded in training checkpoints and
      saved in inference checkpoints.
    model_data: Data the model was built from, saved in inference
      checkpoints.
    trainer: Trainer of the model's parameters.
    stages: Stages of training, run in order.
    batches: Returns batches of inputs and forcings of rollouts over a stage's
      timedelta.
    calibrate: Sets the model's normalization statistics before the first
      step, unless resuming or starting from `initial_checkpoint`. Needed
      otherwise if the model has `StreamNorm` modules.
    initial_checkpoint: Training checkpoint of another run that a run without
      checkpoints of its own starts from, or None to start from the model's
      parameters.
    checkpoint_dir: Directory of training checkpoints.
    inference_checkpoint_dir: Directory of inference checkpoints.
    log_every: Interval in steps between logs of the loss, the global norm of
      its gradient and the number of skipped steps.
    checkpoint_schedule: Steps at which checkpoints are saved, and which are
      preserved. Its boundaries are ends of `stages`, the last among them.
    code_version: Version of the code of the run, recorded in the metadata of
      every checkpoint it saves.
    best: Criteria of the best checkpoints, by the directory of their
      checkpoints, see `checkpointing.best_checkpoint_dir`.
    evaluations: Returns the evaluations of the training state during every
      stage. Called once the model's normalization statistics are set, which
      the evaluations hold.
    loss_evaluation: Returns the evaluation of the loss of rollouts over a
      stage's timedelta, run alongside `evaluations`, if any.
    savers: Returns savers of the metrics of evaluations, and the saver
      logging losses to wandb if any. Called once at the start of the run.
  """

  model: model_lib.Model
  model_config: model_lib.ModelConfig
  model_data: model_data_lib.ModelData
  trainer: training.Trainer
  stages: Sequence[Stage]
  batches: Batches
  calibrate: Callable[[], None] | None
  initial_checkpoint: InitialCheckpoint | None
  checkpoint_dir: str
  inference_checkpoint_dir: str
  log_every: int
  checkpoint_schedule: checkpointing.CheckpointSchedule
  code_version: provenance.CodeVersion
  best: Mapping[str, checkpointing.BestCriterion]
  evaluations: Callable[[], Sequence[_Evaluation]] = list
  loss_evaluation: Callable[[coordinates.TimeDelta], _Evaluation] | None = None
  savers: Callable[[], _Savers] = _no_savers

  def statistics(self) -> nnx.State:
    """Returns the normalization statistics of the model."""
    return nnx.state(self.model, NORMALIZATION_STATISTICS)

  def _metadata(self, step: int) -> dict[str, Any]:
    """Returns the custom metadata of the checkpoints of `step`.

    It names the code that can restore them, and the step, for copies of them
    elsewhere.
    """
    return self.code_version.metadata() | {checkpointing.STEP: step}

  def _save_inference_checkpoint(
      self,
      path: str,
      state: training.TrainState,
      custom_metadata: Mapping[str, Any],
  ) -> None:
    """Saves the inference checkpoint of `state` to `path`, if missing."""
    checkpointing.save_inference_checkpoint(
        path,
        self.model_config,
        self.model_data,
        self.model,
        state.ema_params,
        custom_metadata,
    )

  def _save_best(
      self,
      directory: str,
      criterion: checkpointing.BestCriterion,
      step: int,
      value: float,
      metrics: Mapping[str, float],
      state: training.TrainState,
  ) -> None:
    """Saves the checkpoints of `step` as the best of `criterion`.

    Args:
      directory: Directory of the best checkpoints of `criterion`.
      criterion: The criterion.
      step: Step of `state`.
      value: Value of the criterion's metric at `step`.
      metrics: Values of the metrics of the evaluations of `step`.
      state: The training state.
    """
    metadata = self._metadata(step) | {
        checkpointing.METRICS: dict(metrics),
        checkpointing.BEST: criterion.record(value),
    }

    def write(staged: str) -> None:
      self._save_inference_checkpoint(
          checkpointing.best_inference_checkpoint(staged), state, metadata
      )
      checkpointing.save(
          checkpointing.best_train_checkpoint(staged),
          checkpointing.save_args(state, self.statistics(), self.model_config),
          metadata,
      )

    checkpointing.replace_best(directory, write)
    logging.info(
        'Saved the checkpoints of step %d as the best by %s, whose %s is %s,'
        ' to %s.',
        step,
        criterion.name,
        criterion.metric,
        value,
        directory,
    )

  def _inference_path(self, step: int) -> str:
    """Returns the path of the inference checkpoint of `step`."""
    return os.path.join(self.inference_checkpoint_dir, str(step))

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

  def _start_from(
      self, initial: InitialCheckpoint, state: training.TrainState
  ) -> tuple[int, training.TrainState]:
    """Returns the step and training state a run starts at from `initial`.

    Sets the model's normalization statistics to the checkpoint's, and with
    `initial.reset_optimizer_state` its parameters to the checkpoint's moving
    average of them.

    Args:
      initial: The checkpoint.
      state: Training state of the structure and shardings restored.
    """
    if initial.reset_optimizer_state:
      logging.info(
          'Starting at step 0 from the moving average of parameters and the'
          ' normalization statistics of the training checkpoint %s, with a'
          ' new optimizer state.',
          initial.path,
      )
      ema_params, statistics = checkpointing.restore_ema_params(
          initial.path, state.ema_params, self.statistics()
      )
      nnx.update(self.model, ema_params, statistics)
      return 0, self.trainer.init(self.model)
    logging.info(
        'Continuing from the training checkpoint %s at its step %d: its'
        ' parameters, moving average, optimizer state and normalization'
        ' statistics.',
        initial.path,
        initial.step,
    )
    try:
      state, statistics = checkpointing.restore(
          initial.path, state, self.statistics()
      )
    except ValueError as e:
      raise ValueError(
          f'The training checkpoint {initial.path} cannot be restored into'
          f" this run's training state: {e} If the optimizer differs from"
          ' that of the run that saved it, set'
          ' init_from.reset_optimizer_state to start from its moving average'
          ' of parameters with a new optimizer state.'
      ) from e
    nnx.update(self.model, statistics)
    return initial.step, state

  def run(self) -> training.TrainState:
    """Returns the training state after the last step.

    As in terrax's `RolloutTrainer`, an evaluation evaluates the state after
    `step` training steps if its cadence divides `step + 1`, as well as the
    state before the first step of a run that starts at step 0 and the state
    after the last step, and its metrics are saved under `step`. With the
    metrics of the evaluations at their most frequent cadence is saved the
    mean duration of the training steps since the last such evaluation.
    """
    savers, wandb_saver = self.savers()
    try:
      with checkpointing.termination_requests() as terminating:
        return self._run(savers, wandb_saver, terminating)
    finally:
      if wandb_saver is not None:
        wandb_saver.finish()

  def _run(
      self,
      savers: Sequence[metrics_lib.OnlineMetricsSaver],
      wandb_saver: metrics_lib.WandbMetricsSaver | None,
      terminating: Callable[[], bool],
  ) -> training.TrainState:
    state = self.trainer.init(self.model)
    # Without skipping, the trainer applies non-finite steps, which the run
    # stops on instead.
    finite = None if self.trainer.skip_non_finite else _FiniteCheck()

    def check_finite():
      if finite is not None:
        finite.check()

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
        state, statistics = checkpointing.restore(
            checkpointing.step_path(checkpoints, start),
            state,
            self.statistics(),
        )
        nnx.update(self.model, statistics)
        if schedule.preserves(start):
          self._save_inference_checkpoint(
              self._inference_path(start), state, self._metadata(start)
          )
      elif self.initial_checkpoint is not None:
        start, state = self._start_from(self.initial_checkpoint, state)
        if start >= total_steps:
          logging.warning(
              'Nothing to train: the run continues from step %d of its'
              ' initial checkpoint, and its stages end at step %d.',
              start,
              total_steps,
          )
      else:
        self._start()
      if start >= total_steps:
        return state

      saved_step = start
      best_values = {
          directory: checkpointing.best_value(directory, criterion)
          for directory, criterion in self.best.items()
      }
      for directory, value in best_values.items():
        if value is not None:
          logging.info(
              'The best checkpoints in %s have %s %s.',
              directory,
              self.best[directory].metric,
              value,
          )
      # Step and values of the metrics of the latest evaluations.
      evaluated_step, evaluated = None, {}

      def save_checkpoint(step, force=False):
        # Saves when the schedule does only, unless forced, as on SIGTERM,
        # when there may be no time for an inference checkpoint.
        nonlocal saved_step
        args = checkpointing.save_args(
            state, self.statistics(), self.model_config
        )
        metadata = self._metadata(step)
        if evaluated_step == step:
          metadata[checkpointing.METRICS] = evaluated
        if checkpoints.save(
            step, args=args, force=force, custom_metadata=metadata
        ):
          saved_step = step
          if not force and schedule.preserves(step):
            self._save_inference_checkpoint(
                self._inference_path(step), state, metadata
            )

      def stop_if_terminating(step):
        if not terminating():
          return
        if step > saved_step:
          check_finite()
          save_checkpoint(step, force=True)
        checkpoints.wait_until_finished()
        message = (
            f'Asked to terminate: stopped at step {step} of {total_steps},'
            f' and a relaunch resumes from step {saved_step}.'
        )
        logging.warning(message)
        raise checkpointing.TrainingInterrupted(message)

      def evaluate(step, evaluations):
        nonlocal train_seconds, train_steps, evaluated_step, evaluated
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
        evaluated_step, evaluated = step, metrics_lib.flat_values(metrics)
        for directory, criterion in self.best.items():
          value = evaluated.get(criterion.metric)
          if value is not None and not math.isfinite(value):
            logging.warning(
                'The metric %s of best checkpoints %s is %s at step %s, which'
                ' never replaces them.',
                criterion.metric,
                criterion.name,
                value,
                step,
            )
          if value is not None and criterion.improves(
              value, best_values[directory]
          ):
            self._save_best(directory, criterion, step, value, evaluated, state)
            best_values[directory] = value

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
            # A run resumed from this step evaluates what is due at it, so
            # stopping here skips no evaluation.
            stop_if_terminating(step)
            if due := [
                e
                for e in stage_evaluations
                if (step + 1) % e.cadence == 0 or step == 0
            ]:
              # Waits for the training steps being timed to finish.
              begin = time.time()
              state = jax.block_until_ready(state)
              train_seconds += time.time() - begin
              check_finite()
              evaluate(step, due)
            # Checkpoints follow the evaluations of their step, which a run
            # resumed from one repeats.
            if step > start and checkpoints.should_save(step):
              check_finite()
              save_checkpoint(step)
            # Evaluations take a while, during which the request may come.
            stop_if_terminating(step)
            begin = time.time()
            inputs, forcings = next(batches)
            state, loss, grad_norm, updated_finite = train_step(
                state, step, inputs, forcings
            )
            if finite is not None:
              finite.record(step, loss, grad_norm, updated_finite)
            train_seconds += time.time() - begin
            train_steps += 1
            if (step + 1) % self.log_every == 0 or step + 1 == total_steps:
              # Converting the values waits for the step to finish.
              values = {
                  'loss': float(loss),
                  'grad_norm': float(grad_norm),
                  'skipped_steps': int(state.skipped_steps),
              }
              logging.info(
                  'step %d loss %.6g grad_norm %.6g skipped_steps %d',
                  step,
                  *values.values(),
              )
              if wandb_saver is not None:
                wandb_saver.log_train(step + 1, values)
              # After logging, so that the interval in which training stops is
              # logged too.
              check_finite()
        stage_start = stage_end
      state = jax.block_until_ready(state)
      check_finite()
      train_seconds, train_steps = 0.0, 0
      evaluate(total_steps, stage_evaluations)
      save_checkpoint(total_steps)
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
  with open(argv[1]) as f:
    config = yaml.safe_load(f)
  config = TrainConfig.from_dict(apply_overrides(config, _OVERRIDES.value))
  options = parallelism_from_flags()
  logging.info('Training on %d devices with %s.', jax.device_count(), options)
  try:
    config.run(options)
  except checkpointing.TrainingInterrupted:
    # The conventional status of a process ended by SIGTERM, so that the job
    # counts as interrupted rather than as finished or failed.
    sys.exit(128 + signal.SIGTERM)


if __name__ == '__main__':
  app.run(main)
