"""Training runs tracked on Weights & Biases: their metrics and record.

`WandbMetricsSaver` logs the trainer's online metrics to the active wandb run,
which `start_run` starts for the launcher (`ngcm_tools.launch`) with the
trainer's config and the source the run runs (`provenance`). Training runs have
the job type `JOB_TYPE`; scoring relies on the conventions below.

Each run directory keeps its wandb run's id (`RUN_ID_FILE`), so a run
relaunched into its directory continues the same wandb run as it resumes from
its checkpoint, and the run keeps the trainer's whole fiddle config
(`FIDDLE_CONFIG_FILE`). A run started in a beaker job links to it
(`ngcm_tools.beaker`). A run whose record does not rebuild its source is tagged
`UNREPRODUCIBLE_TAG`. Metrics are plotted against the trainer's step, logged as
`STEP_KEY`, rather than wandb's own step, so a step logged twice (a run resumed
from an earlier checkpoint than its last evaluation, or rolled back after a NaN
loss) is kept as a second point rather than dropped.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import os
import secrets
import tempfile
from typing import Any

from absl import logging
from etils import epath
import fiddle as fdl
from fiddle import daglish
from fiddle import printing
from ngcm_tools import beaker
from terrax.training import trainer
import wandb

# the trainer's step, which every logged metric is plotted against
STEP_KEY = 'trainer/step'
# the wandb job type of training runs; scoring runs' is 'inference'
JOB_TYPE = 'training'
# the file in a run directory that keeps its wandb run's id
RUN_ID_FILE = 'wandb_run_id'
# the file in the wandb run that keeps the trainer's whole fiddle config
FIDDLE_CONFIG_FILE = 'fiddle_config.txt'
# the tag of a run whose record does not rebuild its source
UNREPRODUCIBLE_TAG = 'unreproducible'

_PRIMITIVES = (bool, int, float, str, type(None))


@dataclasses.dataclass
class WandbMetricsSaver(trainer.OnlineMetricsSaver):
  """terrax's online metrics, logged to the active wandb run.

  terrax's own `JsonMetricsSaver` writes the metrics to JSON files; this logs
  them to wandb, and also hands them to `json_metrics_saver` if given, for
  scripts that read the files.

  Each of the trainer's splits is logged under its own prefix (`train/`,
  `eval/`, `eval_ema/`), its timings under `timing/` when the trainer gives
  them, and the step as `STEP_KEY`. The trainer saves on its coordinator
  process only, where the launcher starts the run.

  Attributes:
    json_metrics_saver: a saver of the same metrics to JSON files, or None.
      The launcher puts its files in the run directory's `metrics` if its
      config leaves `metrics_dir` empty.
  """

  json_metrics_saver: trainer.JsonMetricsSaver | None = None

  def __post_init__(self):
    if self.json_metrics_saver and not self.json_metrics_saver.metrics_dir:
      raise ValueError(
          'the JSON metrics saver has no directory: train through'
          ' `ngcm_tools.launch.run_training`, which gives it the run'
          " directory's, or give it a metrics_dir"
      )

  def save(self, step: int, online_metrics: trainer.OnlineEvalMetrics) -> None:
    """Logs `online_metrics` at the trainer's `step`, and saves them as JSON.

    Raises:
      RuntimeError: no wandb run is active.
    """
    if wandb.run is None:
      raise RuntimeError(
          'no wandb run is active to log the metrics to: train through'
          ' `ngcm_tools.launch.run_training`, which starts one'
      )
    wandb.run.log(_metrics_record(step, online_metrics))
    if self.json_metrics_saver:
      self.json_metrics_saver.save(step, online_metrics)


def _metrics_record(
    step: int, online_metrics: trainer.OnlineEvalMetrics
) -> dict[str, float]:
  """The metrics at `step`, keyed as `WandbMetricsSaver` logs them."""
  record = {STEP_KEY: step}
  for split in ('train', 'eval', 'eval_ema'):
    for key, value in getattr(online_metrics, split).items():
      record[f'{split}/{key}'] = value
  for timing in ('seconds_per_evaluation', 'seconds_per_train_step'):
    value = getattr(online_metrics, timing)
    if value is not None:
      record[f'timing/{timing}'] = value
  return record


def config_record(config: fdl.Buildable) -> dict[str, Any]:
  """`config`'s settings, flattened to one entry per setting for wandb.

  Each sub-config shared by several parents (the model, which the data loader
  and every stage's specs also hold) is recorded once, under the first path
  that reaches it. A tuple or list of plain values is kept whole, as a list;
  any other value that is not a plain number, string, bool or None is
  recorded as its `repr`.

  Args:
    config: the trainer's config.

  Returns:
    The settings keyed by their paths in `config`, such as
    `optimization_config.ema_num_steps`.
  """
  record = {}
  kept_whole = []
  # memoizing only the sub-configs, not plain values, which would otherwise
  # be recorded only at the first path to hold an equal value
  for value, path in daglish.iterate(config, memoize_internables=False):
    if any(path[: len(whole)] == whole for whole in kept_whole):
      continue
    key = daglish.path_str(path).removeprefix('.')
    if isinstance(value, _PRIMITIVES):
      record[key] = value
    elif isinstance(value, (tuple, list)) and all(
        isinstance(item, _PRIMITIVES) for item in value
    ):
      record[key] = list(value)
      kept_whole.append(path)
    elif not isinstance(value, (fdl.Buildable, tuple, list, Mapping)):
      record[key] = repr(value)
  return record


def wandb_directory(experiment_dir: str) -> str:
  """Where wandb keeps the local files of the run in `experiment_dir`.

  They are kept in the run directory if it is local, else in `WANDB_DIR`, else
  in a new temporary directory. An online run streams to wandb's server and
  needs no local files once it ends; an offline run's are its only copy until
  `wandb sync` uploads them, so a temporary directory is logged as a warning.
  """
  if '://' not in experiment_dir:
    return experiment_dir
  if os.environ.get('WANDB_DIR'):
    return os.environ['WANDB_DIR']
  temporary = tempfile.mkdtemp(prefix='wandb-')
  if os.environ.get('WANDB_MODE') in ('offline', 'dryrun'):
    logging.warning(
        'wandb keeps this offline run only in %s, a temporary directory:'
        ' upload it with `wandb sync` before the directory is removed, or set'
        ' WANDB_DIR to keep it elsewhere',
        temporary,
    )
  return temporary


def _run_id(experiment_dir: str) -> str:
  """The wandb run id kept in `experiment_dir`, written there if new."""
  path = epath.Path(experiment_dir) / RUN_ID_FILE
  if path.exists():
    return path.read_text().strip()
  path.parent.mkdir(parents=True, exist_ok=True)
  # wandb's ids are lowercase letters and digits
  run_id = secrets.token_hex(8)
  path.write_text(run_id)
  return run_id


def _save_fiddle_config(run: wandb.Run, config: fdl.Buildable) -> None:
  """Saves `config`, as fiddle prints it, as the run's `FIDDLE_CONFIG_FILE`."""
  path = os.path.join(run.dir, FIDDLE_CONFIG_FILE)
  with open(path, 'w') as file:
    file.write(printing.as_str_flattened(config))
  run.save(path, base_path=run.dir, policy='now')


def start_run(
    config: fdl.Buildable,
    experiment_dir: str,
    *,
    entity: str,
    project: str,
    name: str,
    sources: Mapping[str, Mapping[str, Any]],
    source_problems: Sequence[str],
) -> wandb.Run:
  """Starts, or resumes, the wandb run of the training run in `experiment_dir`.

  In a beaker job, the run's notes give the experiment's page and its
  `environment` config the job's identifiers (`beaker.record_job`,
  `beaker.environment`).

  Args:
    config: the trainer's config, recorded as the run's `trainer` config
      (`config_record`) and whole, as fiddle prints it, in its
      `FIDDLE_CONFIG_FILE`.
    experiment_dir: the training run's directory, which keeps the wandb run's
      id (`RUN_ID_FILE`) and, if local, wandb's local files
      (`wandb_directory`).
    entity: the wandb user or team the run is logged to.
    project: the wandb project the run is logged to.
    name: the run's name on wandb.
    sources: the state of the source the run runs, recorded as its `sources`
      config (`provenance.source_states`).
    source_problems: what keeps the record from rebuilding that source,
      recorded as its `source_problems` config; a run with any is tagged
      `UNREPRODUCIBLE_TAG`.

  Returns:
    The run, which logs against the trainer's step (`STEP_KEY`).

  Raises:
    ValueError: `experiment_dir` is empty.
  """
  if not experiment_dir:
    raise ValueError('the run directory is empty: give the training run one')
  directory = wandb_directory(experiment_dir)
  os.makedirs(directory, exist_ok=True)
  run = wandb.init(
      entity=entity,
      project=project,
      name=name,
      id=_run_id(experiment_dir),
      resume='allow',
      job_type=JOB_TYPE,
      dir=directory,
      tags=[UNREPRODUCIBLE_TAG] if source_problems else None,
      config={
          'experiment_dir': experiment_dir,
          'trainer': config_record(config),
          'sources': sources,
          'source_problems': list(source_problems),
          'environment': beaker.environment(),
      },
  )
  beaker.record_job(run)
  run.define_metric(STEP_KEY)
  run.define_metric('*', step_metric=STEP_KEY)
  _save_fiddle_config(run, config)
  return run
