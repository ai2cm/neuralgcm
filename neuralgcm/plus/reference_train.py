"""Trains the model of a YAML configuration as NeuralGCM's reference model.

Usage::

  python -m neuralgcm.plus.reference_train config.yaml [--override KEY=VALUE ...]

The configuration and flags are those of `neuralgcm.plus.train`. The model is
built as a `LearnedParameterizationSpectralDycore`, see `reference_model`, and
trained by terrax's `RolloutTrainer`, so a configuration can be trained with
either the plus `Model` and training loop or the reference model and trainer.

Differences from `neuralgcm.plus.train`:

* At least one evaluation is needed, as `RolloutTrainer` evaluates the loss
  on the batches of the most frequent one.
* The loss is not logged every `log_every` steps. It is recorded with the
  metrics of the most frequent evaluation, as the `loss` evaluation.
* Checkpoints hold the trainer's state, including the model's normalization
  statistics, at `checkpoint_every` steps and at the end of each stage; the
  latest and those at stage ends are kept. They are not interchangeable with
  those of `neuralgcm.plus.train`. Their metadata holds this configuration
  under `plus_train_config`, and an empty fiddle model config, so terrax's
  `untrained_model_from_training_dir` cannot rebuild the model from them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import os
from typing import final

from absl import app
from absl import logging
import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import reference_model
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import train
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import trainer

CONFIG_METADATA_KEY = 'plus_train_config'


@final
@dataclasses.dataclass
class _FanOutSaver(metrics_lib.OnlineMetricsSaver):
  """Saves metrics with each of `savers`."""

  savers: Sequence[metrics_lib.OnlineMetricsSaver]

  def save(self, step, online_metrics):
    for saver in self.savers:
      saver.save(step, online_metrics)


def build_trainer(
    config: train.TrainConfig,
    options: train.Parallelism | None = None,
    online_metrics_saver: metrics_lib.OnlineMetricsSaver | None = None,
) -> trainer.RolloutTrainer:
  """Returns the trainer of the reference model of `config`.

  Args:
    config: Configuration of the training.
    options: Sharding and rematerialization on the devices of this launch,
      see `train.Parallelism`.
    online_metrics_saver: Saver of the metrics of evaluations. Defaults to
      JSON files in the `metrics` directory of the experiment directory.
  """
  if not config.evals:
    raise ValueError(
        'Training the reference model needs an evaluation, on whose batches'
        ' the loss is evaluated.'
    )
  options = options or train.Parallelism()
  mesh = options.build(config.ensemble_size)
  batch_size = train.batch_size_per_device(config.data.batch_size, mesh)
  eval_batch_sizes = [
      train.batch_size_per_device(e.batch_size, mesh) for e in config.evals
  ]
  model_data = config.model_data.load()
  model = reference_model.build(
      config.model, mesh, model_data, nnx.Rngs(config.seed)
  )
  datasets = config.data.open()
  targets = {
      key: list(targets.variables)
      for key, targets in config.loss.targets.items()
  }
  time_sample_offset = timesteps_lib.parse_timedelta(
      config.data.time_sample_offset
  )
  train_time_slice = (
      tuple(config.data.time_slice) if config.data.time_slice else None
  )

  def specs(timedelta, targets: Mapping[str, Sequence[str]]):
    inputs_spec, dynamic_inputs_spec = train.rollout_specs(
        timedelta,
        model.inputs_spec,
        model.dynamic_inputs_spec,
        targets,
        datasets,
    )
    return dict(
        inputs_spec=inputs_spec,
        dynamic_inputs_spec=dynamic_inputs_spec,
        queries_spec=train.target_coords(datasets, targets),
    )

  loss = config.loss.build(train.target_coords(datasets, targets), model_data)
  # As in `train`, the loss is evaluated on samples of the most frequent
  # evaluation.
  frequent = min(config.evals, key=lambda e: e.cadence)
  stages = [
      trainer.TrainStage(
          duration=stage.steps,
          loss=loss,
          time_sample_offset=time_sample_offset,
          train_time_slice=train_time_slice,
          eval_time_slice=tuple(frequent.time_slice),
          batch_size_per_device=batch_size,
          shuffle_buffer_size=config.data.shuffle_buffer_size,
          dataset_rng_seed=config.data.seed,
          random_process_rng_seed=config.seed,
          **specs(stage.timedelta, targets),
      )
      for stage in (s.build() for s in config.stages)
  ]
  evals = [
      trainer.EvalSchema(
          cadence=e.cadence,
          metrics_evaluator=e.build(),
          batch_size_per_device=eval_batch_size,
          num_batches=e.batches,
          time_sample_offset=time_sample_offset,
          train_time_slice=train_time_slice,
          eval_time_slice=tuple(e.time_slice),
          name=e.name,
          **specs(
              e.timedelta(),
              {key: m.variables for key, m in e.metrics.items()},
          ),
      )
      for e, eval_batch_size in zip(config.evals, eval_batch_sizes)
  ]
  calibrators = None
  if (calibration := config.calibration) is not None:
    start, end = calibration.time_slice
    calibrators = [
        model_calibrators.CollectNormalizationStats(
            train_stage_idx=0,
            rng_seed=calibration.seed,
            time_start=start,
            time_end=end,
            batch_count=calibration.batch_count,
        )
    ]
  if online_metrics_saver is None:
    online_metrics_saver = metrics_lib.JsonMetricsSaver(
        os.path.join(config.experiment_dir, 'metrics')
    )
  total_steps = sum(stage.steps for stage in config.stages)
  return trainer.RolloutTrainer(
      experiment_dir=config.experiment_dir,
      model=model,
      data_loader=data_loading.DataLoader(
          datasets,
          parallelism_mesh=mesh,
          loading_partition_schema='horizontal',
      ),
      process_observations=config.loss.process_observations(mesh),
      calibration_modules=calibrators,
      train_schedule=trainer.TrainSchedule(stages),
      eval_schedule=trainer.EvalSchedule(evals),
      optimization_config=trainer.OptimizationConfig(
          optimizer=config.optimizer.build(),
          ema_num_steps=config.ema_num_steps,
      ),
      initial_checkpoint=trainer.InitialCheckpoint(),
      checkpoint_config=trainer.CheckpointConfig(
          save_interval_steps=config.checkpoint_every,
          keep_every_n_steps=total_steps,
          model_config_str='{}',
          metadata={CONFIG_METADATA_KEY: dataclasses.asdict(config)},
      ),
      auto_restart_config=trainer.AutoRestartConfig(),
      remat_config=trainer.RematConfig(**dataclasses.asdict(options.remat)),
      ensemble_axis=cx.SizedAxis('ensemble', config.ensemble_size),
      online_metrics_saver=online_metrics_saver,
  )


def run(
    config: train.TrainConfig, options: train.Parallelism | None = None
) -> None:
  """Trains the reference model of `config`, see `build_trainer`.

  Writes `config` to `config.yaml` in the experiment directory, and saves
  metrics as `train.TrainConfig.run` does.

  Args:
    config: Configuration of the training.
    options: Sharding and rematerialization on the devices of this launch.
  """
  options = options or train.Parallelism()
  config.save()
  savers, wandb_saver = config.savers_for(options)
  try:
    build_trainer(config, options, _FanOutSaver(savers)).run_training()
  finally:
    if wandb_saver is not None:
      wandb_saver.finish()


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.reference_train config.yaml'
        ' [--override KEY=VALUE ...] [--remat YAML] [--z_shards N ...]'
    )
  config = train.load_config(argv[1])
  options = train.parallelism_from_flags()
  logging.info(
      'Training the reference model on %d devices with %s.',
      jax.device_count(),
      options,
  )
  run(config, options)


if __name__ == '__main__':
  app.run(main)
