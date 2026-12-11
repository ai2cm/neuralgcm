"""Trains a `Model` as a YAML configuration describes.

Usage::

  python -m neuralgcm.plus.train config.yaml [--override KEY=VALUE ...]

Each override sets the entry of the configuration at dotted path KEY, such as
``experiment_dir`` or ``stages.0.steps``, to VALUE parsed as YAML.

The configuration is a `TrainConfig`. Training runs its stages in order, saving
checkpoints of the training state and of the model's normalization statistics
to the experiment directory, and resumes
from the latest checkpoint there if there is one. A resumed stage draws batches
from the start of its sample order, as terrax's `RolloutTrainer` does.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import os
import time
from typing import Literal

from absl import app
from absl import flags
from absl import logging
import coordax as cx
import dacite
from flax import nnx
import jax
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import terrax_model
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import training
import numpy as np
import optax
import orbax.checkpoint as ocp
from terrax.core import coordinates
from terrax.core import field_utils
from terrax.core import normalizations
from terrax.core import parallelism
from terrax.core import scales
from terrax.core import spherical_harmonics
from terrax.core import transforms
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

Specs = dict[str, dict[str, cx.Coordinate]]
# Variables of normalization statistics, which are not trained parameters.
_STATISTICS = (normalizations.StreamingCounter, normalizations.StreamingValue)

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


def _levels(
    coord: cx.Coordinate,
) -> coordinates.PressureLevels | coordinates.SigmaLevels | None:
  levels = [
      ax
      for ax in coord.axes
      if isinstance(ax, (coordinates.PressureLevels, coordinates.SigmaLevels))
  ]
  return levels[0] if levels else None


@dataclasses.dataclass
class DataConfig:
  """Datasets read in training.

  Parameters:
    datasets: Path of each dataset, by data key: netCDF if it ends in `.nc`,
      and zarr otherwise. Datasets have a `time` dimension.
    time_slice: First and last initial times of training samples, or all
      times if unset.
    time_sample_offset: Interval between candidate initial times.
    batch_size: Number of samples in a batch on each device of the batch axis
      of the parallelism mesh.
    shuffle_buffer_size: Bytes of data shuffled together.
    seed: Seed of the order of samples.
  """

  datasets: dict[str, str]
  time_slice: list[str] | None = None
  time_sample_offset: str = '6h'
  batch_size: int = 1
  shuffle_buffer_size: int = 2**30
  seed: int = 0

  def __post_init__(self):
    if self.time_slice is not None and len(self.time_slice) != 2:
      raise ValueError(
          f'time_slice must be [start, end], got {self.time_slice}.'
      )

  def open(self) -> dict[str, xarray.Dataset]:
    return {k: _open(path) for k, path in self.datasets.items()}


@dataclasses.dataclass
class TargetsConfig:
  """Targets of one dataset, and the weights of their losses.

  Parameters:
    variables: Weight of the CRPS of each target variable, by name.
    weight: Weight of the dataset's loss in the total loss.
    scales: Name of a scale table of the model data. Targets and predictions
      are multiplied by their variable's scale before their CRPS is taken, so
      scales are about the inverse of a typical CRPS. Every target needs one.
    scale_interpolation: Space vertical profiles of scales are interpolated in.
    min_level: Level below which scales are zero, leaving those levels out of
      the loss.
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
      coords: dict[str, cx.Coordinate],
      model_data: model_data_lib.ModelData,
  ) -> dict[str, cx.Field]:
    table = model_data.scale_table(self.scales)
    scales = {}
    for name in self.variables:
      if name not in table:
        raise ValueError(f'Scale table {self.scales!r} has no {name!r}.')
      levels = _levels(coords[name])
      scale = model_data_lib.scale_field(
          table[name], levels, self.scale_interpolation
      )
      if self.min_level is not None and levels is not None:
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
    getters = None
    if self.scales is not None:
      getters = {
          'crps': transforms.ScaleFields(self._scales(coords, model_data))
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
    weight_by = [weighting.GridAreaWeighting()]
    if self.wavenumber_weighting is not None:
      weight_by.append(self.wavenumber_weighting.build())
    scale_by = []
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
    process_map = {}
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
      learning_rate = optax.exponential_decay(
          init_value=self.learning_rate,
          transition_steps=self.decay.transition_steps,
          transition_begin=self.decay.transition_begin,
          decay_rate=self.decay.decay_rate,
      )
    return optax.chain(
        optax.scale_by_adam(b1=self.b1, b2=self.b2, eps=self.eps),
        optax.scale_by_learning_rate(learning_rate),
    )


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

  def timedelta(self) -> coordinates.TimeDelta:
    """Returns the initial time and target times of rollouts."""
    rollout = timesteps_lib.parse_timedelta(self.rollout)
    interval = timesteps_lib.parse_timedelta(
        self.target_interval or self.rollout
    )
    count, remainder = divmod(rollout, interval)
    if remainder or count < 1:
      raise ValueError(
          f'rollout {self.rollout} is not a multiple of target_interval'
          f' {self.target_interval}.'
      )
    return coordinates.TimeDelta(interval * np.arange(int(count) + 1))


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

  time_slice: list[str]
  batch_count: int = 10
  seed: int = 0

  def __post_init__(self):
    if len(self.time_slice) != 2:
      raise ValueError(
          f'time_slice must be [start, end], got {self.time_slice}'
      )

  def calibrate(
      self,
      model: model_lib.Model,
      loader: data_loading.DataLoader,
      inputs_spec: Specs,
      forcings_spec: Specs,
      queries_spec: Specs,
      time_sample_offset: np.timedelta64,
  ) -> None:
    """Sets the statistics of `model` from samples of `loader`.

    Args:
      model: The model, whose statistics are set in place.
      loader: Loader of the samples.
      inputs_spec: Inputs of the first stage's rollouts, see `rollout_specs`.
      forcings_spec: Forcings of the first stage's rollouts.
      queries_spec: Queries of the targets, observed after the step.
      time_sample_offset: Interval between the initial times of samples.
    """
    stage = terrax_trainer.TrainStage(
        duration=0,
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=forcings_spec,
        queries_spec=queries_spec,
        loss=None,
        time_sample_offset=time_sample_offset,
        train_time_slice=None,
        eval_time_slice=None,
    )
    start, end = self.time_slice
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


@dataclasses.dataclass
class ParallelismConfig:
  """Sharding of training over devices, as terrax's `RolloutTrainer` shards.

  Devices form a mesh of `batch`, `ensemble`, `z`, `x` and `y` axes, see
  terrax's `create_spmd_mesh`, with the devices not used by the other axes on
  the batch axis. Fields are sharded by schemas of partitions of their
  dimensions over axes of the mesh: their `batch` and `ensemble` dimensions
  over the axes of the same names, and other dimensions as
  `field_partitions` describes.

  Parameters:
    ensemble_shards: Size of the ensemble axis, which divides ensembles.
    z_shards: Size of the z axis.
    x_shards: Size of the x axis.
    y_shards: Size of the y axis.
    field_partitions: Mesh axis each dimension of fields is sharded over, by
      dimension, for each schema. Training uses the 'horizontal' and
      'vertical' schemas.
  """

  ensemble_shards: int = 1
  z_shards: int = 1
  x_shards: int = 1
  y_shards: int = 1
  field_partitions: dict[str, dict[str, str]] = dataclasses.field(
      default_factory=lambda: {'horizontal': {}, 'vertical': {}}
  )

  def __post_init__(self):
    shards = {
        'ensemble': self.ensemble_shards,
        'z': self.z_shards,
        'x': self.x_shards,
        'y': self.y_shards,
    }
    for axis, count in shards.items():
      if count < 1:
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

  def build(self) -> parallelism.Mesh:
    """Returns the mesh of the devices of this process."""
    spmd_mesh = terrax_trainer.create_spmd_mesh(
        ensemble_shards=self.ensemble_shards,
        z_shards=self.z_shards,
        x_shards=self.x_shards,
        y_shards=self.y_shards,
    )
    return terrax_trainer.create_training_mesh(spmd_mesh, self.field_partitions)


@dataclasses.dataclass
class EvalMetricsConfig:
  """RMSE and CRPS of variables of a dataset at pressure levels and lead times.

  As the demo configuration evaluates them, each metric is the mean over the
  ensemble, the batch and the area-weighted horizontal grid of one variable at
  one level and one lead time. Values are keyed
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
            coordinates.TimeDelta([np.timedelta64(hours, 'h')]),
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
    batch_size: Number of samples in a batch on each device of the batch axis
      of the parallelism mesh.
  """

  name: str
  cadence: int
  rollout: str
  target_interval: str
  time_slice: list[str]
  metrics: dict[str, EvalMetricsConfig]
  batches: int = 1
  batch_size: int = 1

  def __post_init__(self):
    if self.name == 'loss':
      raise ValueError('Evaluation name "loss" is the loss evaluation\'s.')
    if self.cadence < 1 or self.batches < 1 or self.batch_size < 1:
      raise ValueError('cadence, batches and batch_size must be positive.')
    if len(self.time_slice) != 2:
      raise ValueError(
          f'time_slice must be [start, end], got {self.time_slice}.'
      )
    if not self.metrics:
      raise ValueError('An evaluation needs metrics of at least one dataset.')
    rollout_hours = self.timedelta().deltas[-1] / np.timedelta64(1, 'h')
    for key, metrics in self.metrics.items():
      if max(metrics.lead_times_in_hours) > rollout_hours:
        raise ValueError(
            f'Lead times of {key} exceed the rollout of {self.rollout}.'
        )

  def timedelta(self) -> coordinates.TimeDelta:
    """Returns the initial time and target times of rollouts."""
    return StageConfig(0, self.rollout, self.target_interval).timedelta()

  def build(self) -> evaluators.NestedEvaluators:
    """Returns the evaluator of the metrics."""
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


@dataclasses.dataclass
class TrainConfig:
  """Configuration of training a model.

  Parameters:
    experiment_dir: Directory of checkpoints and of a copy of the config.
    model: The model.
    model_data: Data the model is built from.
    data: Datasets of inputs, forcings and targets.
    loss: Loss of rollouts.
    stages: Stages of training, run in order.
    optimizer: Optimizer of the model's parameters.
    calibration: Collection of the model's normalization statistics, if any.
    parallelism: Sharding of training over devices.
    remat: Rematerialization of rollouts in the backward pass.
    evals: Evaluations during training. Their metrics are saved as JSON in
      the `metrics` directory of the experiment directory.
    wandb: Run that losses and evaluations are also logged to, if any.
    ensemble_size: Number of ensemble members of each sample.
    ema_num_steps: Number of steps the moving average of parameters spans.
    seed: Seed of the model's initial parameters and ensemble keys.
    log_every: Interval in steps between logs of the loss.
    checkpoint_every: Interval in steps between checkpoints. A checkpoint is
      also saved after the last step.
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
  parallelism: ParallelismConfig = dataclasses.field(
      default_factory=ParallelismConfig
  )
  remat: training.RematConfig = dataclasses.field(
      default_factory=training.RematConfig
  )
  evals: list[EvalConfig] = dataclasses.field(default_factory=list)
  wandb: WandbConfig | None = None
  ensemble_size: int = 2
  ema_num_steps: int = 100
  seed: int = 0
  log_every: int = 10
  checkpoint_every: int = 1000

  def __post_init__(self):
    names = [e.name for e in self.evals]
    if len(set(names)) != len(names):
      raise ValueError(f'Evaluations must have unique names, got {names}.')

  @classmethod
  def from_dict(cls, config: dict) -> TrainConfig:
    return dacite.from_dict(cls, config, config=dacite.Config(strict=True))

  def run(self) -> training.TrainState:
    """Trains the model, returning the training state after the last step."""
    return _Run(self).run()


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
        metrics_lib.summed(
            self.step_fn(params, batch, inputs, forcings)
            for batch, (inputs, forcings) in enumerate(data)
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


class _Run:
  """State of a run of training, shared by its stages."""

  def __init__(self, config: TrainConfig):
    self.config = config
    self.mesh = config.parallelism.build()
    self.model_data = config.model_data.load()
    self.model = config.model.build(
        self.mesh, self.model_data, nnx.Rngs(config.seed)
    )
    self.datasets = config.data.open()
    self.loader = data_loading.DataLoader(
        self.datasets,
        parallelism_mesh=self.mesh,
        loading_partition_schema='horizontal',
    )
    self.targets = {
        key: list(targets.variables)
        for key, targets in config.loss.targets.items()
    }
    self.coords = {
        key: {name: _coordinate(self.datasets[key], name) for name in names}
        for key, names in self.targets.items()
    }
    self.trainer = training.Trainer(
        optimizer=config.optimizer.build(),
        loss=config.loss.build(self.coords, self.model_data),
        queries_spec=self.coords,
        ensemble_axis=cx.SizedAxis('ensemble', config.ensemble_size),
        ema_num_steps=config.ema_num_steps,
        random_process_rng_seed=config.seed,
        process_observations=config.loss.process_observations(self.mesh),
        mesh=self.mesh,
        remat=config.remat,
    )
    self.evaluations = [self._evaluation(e) for e in config.evals]

  def _specs(
      self,
      timedelta: coordinates.TimeDelta,
      targets: Mapping[str, Sequence[str]],
  ) -> tuple[Specs, Specs]:
    return rollout_specs(
        timedelta,
        self.model.inputs_spec,
        self.model.forcings_spec,
        targets,
        self.datasets,
    )

  def _time_sample_offset(self) -> np.timedelta64:
    return timesteps_lib.parse_timedelta(self.config.data.time_sample_offset)

  def _batches(
      self, stage: StageConfig
  ) -> Iterator[tuple[training.Datasets, training.Datasets]]:
    inputs_spec, forcings_spec = self._specs(stage.timedelta(), self.targets)
    data = self.config.data
    return self.loader.build_train_inputs(
        inputs_spec,
        forcings_spec,
        batch_size_per_device=data.batch_size,
        shuffle_buffer_size_in_bytes=data.shuffle_buffer_size,
        dataset_rng_seed=data.seed,
        time_sample_offset=self._time_sample_offset(),
        dataset_time_slice=tuple(data.time_slice) if data.time_slice else None,
    )

  def _new_evaluation(
      self,
      name: str,
      cadence: int,
      timedelta: coordinates.TimeDelta,
      targets: Mapping[str, Sequence[str]],
      samples: EvalConfig,
      metrics: evaluators.NestedEvaluators | None,
      loss: training.LossEvaluator | None,
  ) -> _Evaluation:
    """Returns an evaluation of rollouts to the times of `timedelta`.

    Args:
      name: Name of the evaluation.
      cadence: Interval in steps between evaluations.
      timedelta: Initial time and target times of rollouts.
      targets: Names of target variables, by data key.
      samples: Evaluation whose batches of samples are evaluated.
      metrics: Evaluator of metrics, if any.
      loss: Evaluator of a loss, if any.
    """
    inputs_spec, forcings_spec = self._specs(timedelta, targets)
    queries_spec = {
        key: {name: _coordinate(self.datasets[key], name) for name in names}
        for key, names in targets.items()
    }
    evaluated = [e for e in (metrics, loss) if e is not None]

    def data(time_slice):
      return self.loader.build_eval_inputs(
          inputs_spec,
          forcings_spec,
          dataset_time_slice=tuple(time_slice) if time_slice else None,
          batch_size_per_device=samples.batch_size,
          time_sample_offset=self._time_sample_offset(),
          batch_count=samples.batches,
          balance_diurnal_cycle=True,
      )

    return _Evaluation(
        name=name,
        cadence=cadence,
        metrics=metrics,
        loss=loss,
        step_fn=self.trainer.eval_step_fn(self.model, evaluated, queries_spec),
        train_data=data(self.config.data.time_slice),
        eval_data=data(samples.time_slice),
    )

  def _evaluation(self, config: EvalConfig) -> _Evaluation:
    targets = {key: m.variables for key, m in config.metrics.items()}
    return self._new_evaluation(
        config.name,
        config.cadence,
        config.timedelta(),
        targets,
        config,
        metrics=config.build(),
        loss=None,
    )

  def _loss_evaluation(self, stage: StageConfig) -> _Evaluation | None:
    """Returns the evaluation of the loss of `stage`, if there are evals.

    As in terrax's `RolloutTrainer`, it evaluates the batches of the most
    frequent evaluation, at its cadence.
    """
    if not self.config.evals:
      return None
    frequent = min(self.config.evals, key=lambda e: e.cadence)
    return self._new_evaluation(
        'loss',
        frequent.cadence,
        stage.timedelta(),
        self.targets,
        frequent,
        metrics=None,
        loss=self.trainer.loss,
    )

  def _calibrate(self, calibration: CalibrationConfig) -> None:
    logging.info('Collecting normalization statistics.')
    inputs_spec, forcings_spec = self._specs(
        self.config.stages[0].timedelta(), self.targets
    )
    calibration.calibrate(
        self.model,
        self.loader,
        inputs_spec,
        forcings_spec,
        self.coords,
        self._time_sample_offset(),
    )

  def _statistics(self) -> nnx.State:
    return nnx.state(self.model, _STATISTICS)

  def _savers(
      self,
  ) -> tuple[
      list[metrics_lib.OnlineMetricsSaver],
      metrics_lib.WandbMetricsSaver | None,
  ]:
    """Returns savers of metrics, and the saver logging to wandb if any."""
    config = self.config
    # Only the first process saves metrics, as terrax's `RolloutTrainer` does.
    if jax.process_index() != 0:
      return [], None
    savers = [
        metrics_lib.JsonMetricsSaver(
            os.path.join(config.experiment_dir, 'metrics')
        )
    ]
    wandb_saver = None
    if config.wandb is not None:
      run = wandb.init(
          project=config.wandb.project,
          entity=config.wandb.entity,
          name=config.wandb.name,
          config=dataclasses.asdict(config),
      )
      wandb_saver = metrics_lib.WandbMetricsSaver(run)
      savers.append(wandb_saver)
    return savers, wandb_saver

  def run(self) -> training.TrainState:
    config = self.config
    os.makedirs(config.experiment_dir, exist_ok=True)
    with open(os.path.join(config.experiment_dir, 'config.yaml'), 'w') as f:
      yaml.safe_dump(dataclasses.asdict(config), f, sort_keys=False)
    savers, wandb_saver = self._savers()
    state = self.trainer.init(self.model)
    # Checkpoints hold the training state and the normalization statistics.
    treedef = jax.tree.structure((state, self._statistics()))
    total_steps = sum(stage.steps for stage in config.stages)
    with ocp.CheckpointManager(
        os.path.join(config.experiment_dir, 'checkpoints'),
        options=ocp.CheckpointManagerOptions(max_to_keep=2),
    ) as checkpoints:
      start = checkpoints.latest_step() or 0
      if start:
        logging.info('Resuming from the checkpoint of step %d.', start)
        leaves = checkpoints.restore(
            start,
            args=ocp.args.StandardRestore(
                jax.tree.leaves((state, self._statistics()))
            ),
        )
        state, statistics = jax.tree.unflatten(treedef, leaves)
        nnx.update(self.model, statistics)
      elif config.calibration is not None:
        self._calibrate(config.calibration)
      train_step = self.trainer.train_step_fn(self.model)
      stage_start = 0
      for stage in config.stages:
        stage_end = stage_start + stage.steps
        if start < stage_end:
          batches = self._batches(stage)
          evaluations = self.evaluations
          if (loss_evaluation := self._loss_evaluation(stage)) is not None:
            evaluations = [loss_evaluation, *evaluations]
          state = self._run_stage(
              state,
              train_step,
              batches,
              range(max(start, stage_start), stage_end),
              evaluations,
              savers,
              wandb_saver,
              checkpoints,
              total_steps,
          )
        stage_start = stage_end
      checkpoints.wait_until_finished()
    return state

  def _run_stage(
      self,
      state: training.TrainState,
      train_step: training.TrainStepFn,
      batches: Iterator[tuple[training.Datasets, training.Datasets]],
      steps: range,
      evaluations: Sequence[_Evaluation],
      savers: Sequence[metrics_lib.OnlineMetricsSaver],
      wandb_saver: metrics_lib.WandbMetricsSaver | None,
      checkpoints: ocp.CheckpointManager,
      total_steps: int,
  ) -> training.TrainState:
    """Returns `state` after the training steps `steps` of a stage.

    After a step, evaluations whose cadence divides the number of steps taken
    evaluate the training state, and their metrics are saved under that
    number, with the mean duration of the training steps since the last
    evaluation, including loading batches and saving checkpoints.
    """
    config = self.config
    since, since_step = time.time(), steps.start
    for step in steps:
      inputs, forcings = next(batches)
      state, loss = train_step(state, step, inputs, forcings)
      taken = step + 1
      if taken % config.log_every == 0 or taken == total_steps:
        logging.info('step %d loss %.6g', step, loss)
        if wandb_saver is not None:
          wandb_saver.log_loss(taken, float(loss))
      if taken % config.checkpoint_every == 0 or taken == total_steps:
        leaves = jax.tree.leaves((state, self._statistics()))
        checkpoints.save(taken, args=ocp.args.StandardSave(leaves))
      if due := [e for e in evaluations if taken % e.cadence == 0]:
        state = jax.block_until_ready(state)
        seconds_per_step = (time.time() - since) / (taken - since_step)
        metrics = metrics_lib.merged(e.evaluate(state) for e in due)
        metrics.seconds_per_train_step = seconds_per_step
        for saver in savers:
          saver.save(taken, metrics)
        since, since_step = time.time(), taken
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


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.train config.yaml'
        ' [--override KEY=VALUE ...]'
    )
  with open(argv[1]) as f:
    config = yaml.safe_load(f)
  config = TrainConfig.from_dict(apply_overrides(config, _OVERRIDES.value))
  config.run()


if __name__ == '__main__':
  app.run(main)
