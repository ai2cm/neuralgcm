"""Trains a `Model` as a YAML configuration describes.

Usage::

  python -m neuralgcm.plus.train config.yaml

The configuration is a `TrainConfig`. Training runs its stages in order, saving
checkpoints of the training state to the experiment directory, and resumes
from the latest checkpoint there if there is one. A resumed stage draws batches
from the start of its sample order, as terrax's `RolloutTrainer` does.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import dataclasses
import os
import time

from absl import app
from absl import logging
import coordax as cx
import dacite
from flax import nnx
import jax
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import training
import numpy as np
import optax
import orbax.checkpoint as ocp
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.metrics import weighting
from terrax.training import data_loading
import xarray
import yaml

Specs = dict[str, dict[str, cx.Coordinate]]

_LOSS_DIMS = (
    'ensemble',
    'batch',
    'pressure',
    'sigma',
    'longitude',
    'latitude',
)


def _open(path: str) -> xarray.Dataset:
  if path.endswith('.nc'):
    return xarray.open_dataset(path)
  return xarray.open_zarr(path)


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
    batch_size: Number of samples in a batch.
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
class LossConfig:
  """CRPS of target variables, as an area-weighted mean.

  The CRPS of each target is averaged over ensembles, the batch, vertical
  levels and the horizontal grid, weighting grid cells by area, and the
  averages summed over targets and target times.

  Parameters:
    targets: Names of target variables, by data key.
    scales: Name of a scale table of the model data, by data key. Targets of
      the dataset and their predictions are divided by their scale.
  """

  targets: dict[str, list[str]]
  scales: dict[str, str] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    if unknown := sorted(set(self.scales) - set(self.targets)):
      raise ValueError(f'Scales for datasets {unknown} without targets.')

  def build(
      self, coords: Specs, model_data: model_data_lib.ModelData
  ) -> evaluators.FlattenedEvaluator:
    """Returns the loss evaluator for targets on `coords`."""
    scales = {}
    for key, table_name in self.scales.items():
      table = model_data.scale_table(table_name)
      for name in self.targets[key]:
        if name not in table:
          raise ValueError(f'Scale table {table_name!r} has no {name!r}.')
        scale = model_data_lib.scale_field(
            table[name], _levels(coords[key][name])
        )
        scales[f'{key}.{name}'] = 1 / scale
    flat = [
        f'{k}.{name}' for k, names in self.targets.items() for name in names
    ]
    getter = transforms.ScaleFields(
        {k: scales.get(k, cx.field(1.0)) for k in flat}
    )
    return evaluators.FlattenedEvaluator(
        evaluators.Evaluator(
            metrics={'crps': probabilistic_losses.CRPS()},
            getters={'crps': getter},
            aggregators={
                'crps': aggregation.Aggregator(
                    dims_to_reduce=_LOSS_DIMS,
                    weight_by=[weighting.GridAreaWeighting()],
                    scale_by=[],
                )
            },
        )
    )


@dataclasses.dataclass
class OptimizerConfig:
  """Adam, with a constant learning rate.

  Parameters:
    learning_rate: Learning rate.
    b1: Decay rate of the moving average of gradients.
    b2: Decay rate of the moving average of squared gradients.
    eps: Term added to the denominator for numerical stability.
  """

  learning_rate: float = 5e-4
  b1: float = 0.9
  b2: float = 0.95
  eps: float = 1e-6

  def build(self) -> optax.GradientTransformation:
    return optax.chain(
        optax.scale_by_adam(b1=self.b1, b2=self.b2, eps=self.eps),
        optax.scale_by_learning_rate(self.learning_rate),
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
  ensemble_size: int = 2
  ema_num_steps: int = 100
  seed: int = 0
  log_every: int = 10
  checkpoint_every: int = 1000

  @classmethod
  def from_dict(cls, config: dict) -> TrainConfig:
    return dacite.from_dict(cls, config, config=dacite.Config(strict=True))

  def run(self) -> training.TrainState:
    """Trains the model, returning the training state after the last step."""
    return _Run(self).run()


class _Run:
  """State of a run of training, shared by its stages."""

  def __init__(self, config: TrainConfig):
    self.config = config
    model_data = config.model_data.load()
    self.model = config.model.build(
        parallelism.Mesh(), model_data, nnx.Rngs(config.seed)
    )
    self.datasets = config.data.open()
    self.loader = data_loading.DataLoader(self.datasets)
    self.coords = {
        key: {name: _coordinate(self.datasets[key], name) for name in names}
        for key, names in config.loss.targets.items()
    }
    self.loss = config.loss.build(self.coords, model_data)
    self.trainer = training.Trainer(
        optimizer=config.optimizer.build(),
        loss=self.loss,
        queries_spec=self.coords,
        ensemble_axis=cx.SizedAxis('ensemble', config.ensemble_size),
        ema_num_steps=config.ema_num_steps,
        random_process_rng_seed=config.seed,
    )

  def _specs(self, timedelta: coordinates.TimeDelta) -> tuple[Specs, Specs]:
    """Returns the specs of inputs and forcings of rollouts over `timedelta`."""
    initial = coordinates.TimeDelta(timedelta.deltas[:1])
    inputs = {}
    for key, spec in self.model.inputs_spec.items():
      if key in self.datasets:
        names = [k for k in spec if k != 'time']
        inputs[key] = (names, initial)
    for key, names in self.config.loss.targets.items():
      initial_names = inputs.get(key, ([], None))[0]
      inputs[key] = (list(dict.fromkeys(initial_names + names)), timedelta)
    forcings = {
        key: ([k for k in spec if k != 'time'], timedelta)
        for key, spec in self.model.forcings_spec.items()
    }

    def timed(variables):
      specs = {}
      for key, (names, td) in variables.items():
        if key not in self.datasets:
          raise ValueError(f'No dataset {key!r} in data.datasets.')
        specs[key] = {
            name: cx.coords.compose(td, _coordinate(self.datasets[key], name))
            for name in names
        } | {'time': td}
      return specs

    return timed(inputs), timed(forcings)

  def _batches(
      self, stage: StageConfig
  ) -> Iterator[tuple[training.Datasets, training.Datasets]]:
    inputs_spec, forcings_spec = self._specs(stage.timedelta())
    data = self.config.data
    return self.loader.build_train_inputs(
        inputs_spec,
        forcings_spec,
        batch_size_per_device=data.batch_size,
        shuffle_buffer_size_in_bytes=data.shuffle_buffer_size,
        dataset_rng_seed=data.seed,
        time_sample_offset=timesteps_lib.parse_timedelta(
            data.time_sample_offset
        ),
        dataset_time_slice=tuple(data.time_slice) if data.time_slice else None,
    )

  def run(self) -> training.TrainState:
    config = self.config
    os.makedirs(config.experiment_dir, exist_ok=True)
    with open(os.path.join(config.experiment_dir, 'config.yaml'), 'w') as f:
      yaml.safe_dump(dataclasses.asdict(config), f, sort_keys=False)
    state = self.trainer.init(self.model)
    treedef = jax.tree.structure(state)
    total_steps = sum(stage.steps for stage in config.stages)
    with ocp.CheckpointManager(
        os.path.join(config.experiment_dir, 'checkpoints'),
        options=ocp.CheckpointManagerOptions(max_to_keep=2),
    ) as checkpoints:
      start = checkpoints.latest_step() or 0
      if start:
        logging.info('Resuming from the checkpoint of step %d.', start)
        leaves = checkpoints.restore(
            start, args=ocp.args.StandardRestore(jax.tree.leaves(state))
        )
        state = jax.tree.unflatten(treedef, leaves)
      train_step = self.trainer.train_step_fn(self.model)
      stage_start = 0
      for stage in config.stages:
        stage_end = stage_start + stage.steps
        if start < stage_end:
          batches = self._batches(stage)
          for step in range(max(start, stage_start), stage_end):
            inputs, forcings = next(batches)
            begin = time.time()
            state, loss = train_step(state, step, inputs, forcings)
            if (step + 1) % config.log_every == 0 or step + 1 == total_steps:
              logging.info(
                  'step %d loss %.6g (%.2fs)', step, loss, time.time() - begin
              )
            if (step + 1) % config.checkpoint_every == 0 or (
                step + 1 == total_steps
            ):
              checkpoints.save(
                  step + 1, args=ocp.args.StandardSave(jax.tree.leaves(state))
              )
        stage_start = stage_end
      checkpoints.wait_until_finished()
    return state


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError('Usage: python -m neuralgcm.plus.train config.yaml')
  with open(argv[1]) as f:
    config = TrainConfig.from_dict(yaml.safe_load(f))
  config.run()


if __name__ == '__main__':
  app.run(main)
