"""Runs a trainer config through neuralgcm's launcher, tracked on wandb.

`run_training` first starts a wandb run on the coordinator process
(`tracking.start_run`) with the trainer's config and the state of its source
(`provenance`), and the config's `tracking.WandbMetricsSaver` logs the trainer's
metrics to it; then neuralgcm's launcher (`neuralgcm.training.rollout_training`)
runs the trainer. A run relaunched into its directory resumes its checkpoint
and its wandb run. To also write the metrics to JSON files, the config gives the
saver one:

  config.online_metrics_saver = fdl.Config(
      tracking.WandbMetricsSaver,
      json_metrics_saver=fdl.Config(trainer.JsonMetricsSaver, metrics_dir=''))

whose files go in the run directory's `metrics`, as neuralgcm's launcher puts
terrax's own.

It refuses to start unless the run's record rebuilds its source
(`provenance.source_problems`): this repository's changes committed and
pushed, its submodules at their pins. `allow_unreproducible` starts it anyway,
tagged `unreproducible` on wandb, for a run that need not be reproduced.
"""

import copy
import os

import fiddle as fdl
from neuralgcm.training import rollout_training
from ngcm_tools import provenance
from ngcm_tools import tracking
from terrax.training import trainer


def default_wandb_name(experiment_dir: str) -> str:
  """The wandb name of the training run in `experiment_dir`: its last part."""
  return os.path.basename(experiment_dir.rstrip('/'))


def with_json_metrics_directory(
    config: fdl.Buildable[trainer.RolloutTrainer], experiment_dir: str
) -> fdl.Buildable[trainer.RolloutTrainer]:
  """`config`, its JSON metrics written to the run directory if unplaced.

  Returns:
    A copy of `config` whose `WandbMetricsSaver`'s `json_metrics_saver`, if it
    has one with an empty `metrics_dir`, writes to `experiment_dir`'s
    `metrics`, as neuralgcm's launcher places terrax's `JsonMetricsSaver`.
  """
  config = copy.deepcopy(config)
  saver = config.online_metrics_saver
  # neuralgcm's launcher places terrax's saver, but not one this one holds
  if fdl.get_callable(saver) is not tracking.WandbMetricsSaver:
    return config
  json_saver = saver.json_metrics_saver
  if json_saver is not None and not fdl.ordered_arguments(json_saver).get(
      'metrics_dir'
  ):
    json_saver.metrics_dir = os.path.join(experiment_dir, 'metrics')
  return config


def run_training(
    config: fdl.Buildable[trainer.RolloutTrainer],
    experiment_dir: str,
    *,
    entity: str,
    project: str,
    name: str,
    allow_unreproducible: bool,
) -> None:
  """Runs the trainer `config` in `experiment_dir`, tracked on wandb.

  Args:
    config: the trainer's config, which neuralgcm's launcher builds and runs.
    experiment_dir: the run's directory.
    entity: the wandb user or team the run is logged to.
    project: the wandb project the run is logged to.
    name: the run's name on wandb.
    allow_unreproducible: whether to start a run whose record does not
      rebuild its source (`provenance.source_problems`).

  Raises:
    RuntimeError: the record does not rebuild the source, and
      `allow_unreproducible` is False.
  """
  sources, source_problems = provenance.source_record(allow_unreproducible)
  config = with_json_metrics_directory(config, experiment_dir)
  if not trainer.is_coordinator():
    rollout_training.run_training(config, experiment_dir=experiment_dir)
    return
  # the run ends marked failed if training raises
  with tracking.start_run(
      config,
      experiment_dir,
      entity=entity,
      project=project,
      name=name,
      sources=sources,
      source_problems=source_problems,
  ):
    rollout_training.run_training(config, experiment_dir=experiment_dir)
