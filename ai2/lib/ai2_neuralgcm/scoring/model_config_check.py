"""Whether a stored model config, restored into in place of the one a training run lost, is the model it trained.

A config that differs from the trained model's only in settings that hold no parameters (a time step, a filter's
strength) restores a checkpoint without error and scores another model, so `FallbackCheck` compares the fallback
config with the training run's own record on wandb: the trainer's whole fiddle config, as our training launcher
({TEMP}'s `neuralgcm_ocean.launch`) saves it in the run's `tracking.FIDDLE_CONFIG_FILE` (`fiddle.printing.as_str_flattened`, one line per setting). Its
lines under the trainer's `model` (`TRAINER_MODEL_FIELD`) must equal the fallback config's printed the same way,
except for

- the model's device mesh (`spmd_mesh`), which the trainer sets for its accelerators and terrax's trainer clears
  before saving the config into the checkpoint (`terrax.core.parallelism.update_mesh_properties(..., mesh=None)`),
  as terrax's loader sets it anew for wherever the model is restored (`attrs_to_update=('spmd_mesh',)`); and
- the memory addresses in the printed defaults that are functions (`<function f at 0x7f...>`), which differ by
  process.

It refuses a mismatch, or a run it cannot check, unless told to allow it. `forecasts.model_from_training_checkpoint`
returns the outcome for the scoring run's config: `MATCHED`, `MISMATCH_OVERRIDDEN`, `UNCHECKED_OVERRIDDEN`, or
`NOT_NEEDED` where the run kept its own config.
"""

import dataclasses
import difflib
import logging
import pathlib
import re
import tempfile

import fiddle as fdl
from fiddle import printing
from ai2_neuralgcm import tracking
import wandb

# the outcomes of the check, recorded as a scoring run's `model_config_check`
MATCHED = 'matched'
MISMATCH_OVERRIDDEN = 'mismatch-overridden'
UNCHECKED_OVERRIDDEN = 'unchecked-overridden'
NOT_NEEDED = 'not-needed'
# the field of terrax's trainer config that holds the model's config
TRAINER_MODEL_FIELD = 'model'
# the attribute of the model's meshes that the trainer sets for its accelerators, and terrax clears when it saves
_MESH_ATTRIBUTE = 'spmd_mesh'
# the differing lines quoted in a refusal
_QUOTED_DIFFERENCES = 20
_ADDRESS = re.compile(r' at 0x[0-9a-fA-F]+')


class ModelConfigMismatchError(ValueError):
  """The fallback config differs from the model the training run trained."""


class TrainingRecordUnavailableError(RuntimeError):
  """The training run's record of its model could not be read."""


def _comparable(lines: list[str]) -> list[str]:
  """`lines` without the mesh's, and with functions' addresses masked."""
  mesh = re.compile(rf'\.{_MESH_ATTRIBUTE}[.:\[]')
  return [
      _ADDRESS.sub(' at 0x?', line) for line in lines if not mesh.search(line)
  ]


def printed_model_config(model_config: fdl.Buildable) -> list[str]:
  """`model_config`'s settings as they appear in a trainer's saved fiddle config, made comparable."""
  printed = printing.as_str_flattened(model_config).splitlines()
  return _comparable([f'{TRAINER_MODEL_FIELD}.{line}' for line in printed])


def trained_model_config(trainer_fiddle_config: str) -> list[str]:
  """The model's settings in a trainer's saved fiddle config (`tracking.FIDDLE_CONFIG_FILE`), made comparable.

  Raises:
    TrainingRecordUnavailableError: the config holds no model.
  """
  prefix = f'{TRAINER_MODEL_FIELD}.'
  lines = [
      line
      for line in trainer_fiddle_config.splitlines()
      if line.startswith(prefix)
  ]
  if not lines:
    raise TrainingRecordUnavailableError(
        f"the training run's fiddle config holds no {prefix}* settings"
    )
  return _comparable(lines)


def differences(trained: list[str], fallback: list[str]) -> list[str]:
  """The lines that differ between the trained model's settings and the fallback's: '-' trained, '+' fallback."""
  return [
      line
      for line in difflib.unified_diff(trained, fallback, lineterm='', n=0)
      if line[:1] in '+-' and not line.startswith(('---', '+++'))
  ]


def training_fiddle_config(
    entity: str | None, project: str | None, run_id: str | None
) -> str:
  """The trainer's fiddle config that training run `run_id` saved on wandb (`tracking.FIDDLE_CONFIG_FILE`).

  Raises:
    TrainingRecordUnavailableError: the run id, entity or project is missing, or wandb does not give the file.
  """
  if not run_id:
    raise TrainingRecordUnavailableError(
        'the training run directory keeps no wandb run id'
        f' ({tracking.RUN_ID_FILE})'
    )
  if not entity or not project:
    raise TrainingRecordUnavailableError(
        f'no wandb entity or project to find run {run_id} in (entity'
        f' {entity!r}, project {project!r}): give --wandb-entity and'
        ' --wandb-project, or set WANDB_ENTITY and WANDB_PROJECT'
    )
  path = f'{entity}/{project}/{run_id}'
  with tempfile.TemporaryDirectory() as directory:
    try:
      wandb.Api().run(path).file(tracking.FIDDLE_CONFIG_FILE).download(
          root=directory, replace=True
      )
      return pathlib.Path(directory, tracking.FIDDLE_CONFIG_FILE).read_text()
    # wandb raises its own errors, requests', or OSError when it cannot be reached or lacks the run or file
    except Exception as error:  # pylint: disable=broad-exception-caught
      raise TrainingRecordUnavailableError(
          f'could not read {tracking.FIDDLE_CONFIG_FILE} of wandb run {path}:'
          f' {error!r}'
      ) from error


@dataclasses.dataclass(frozen=True)
class FallbackCheck:
  """Checks a fallback model config against the record on wandb of the training run it is to restore.

  Attributes:
    entity: the wandb entity of the training run.
    project: the wandb project of the training run.
    training_run_id: the training run's wandb id, as its run directory keeps it; None if it keeps none.
    allow_mismatch: whether to restore into the config, with a warning, when it differs from the trained model or
      the run's record cannot be read, rather than refuse.
  """

  entity: str | None
  project: str | None
  training_run_id: str | None
  allow_mismatch: bool = False

  def __call__(self, model_config: fdl.Buildable) -> str:
    """The outcome of checking `model_config`: `MATCHED`, `MISMATCH_OVERRIDDEN` or `UNCHECKED_OVERRIDDEN`.

    Raises:
      ModelConfigMismatchError: `model_config` is not the trained model's, and mismatches are not allowed.
      TrainingRecordUnavailableError: the training run's record cannot be read, and mismatches are not allowed.
    """
    try:
      trained = trained_model_config(
          training_fiddle_config(
              self.entity, self.project, self.training_run_id
          )
      )
    except TrainingRecordUnavailableError as error:
      if not self.allow_mismatch:
        raise TrainingRecordUnavailableError(
            f'{error}; the fallback model config cannot be checked against the'
            ' trained model. Pass --allow-model-config-mismatch to score with'
            ' it unchecked.'
        ) from error
      logging.warning(
          'restoring into the fallback model config unchecked, as allowed: %s',
          error,
      )
      return UNCHECKED_OVERRIDDEN
    differing = differences(trained, printed_model_config(model_config))
    if not differing:
      logging.info(
          'the fallback model config matches the model of wandb run %s',
          self.training_run_id,
      )
      return MATCHED
    quoted = '\n'.join(differing[:_QUOTED_DIFFERENCES])
    message = (
        'the fallback model config differs from the model of wandb run'
        f' {self.training_run_id} in {len(differing)} lines (- trained, +'
        f' fallback):\n{quoted}'
    )
    if not self.allow_mismatch:
      raise ModelConfigMismatchError(
          f'{message}\nPass --allow-model-config-mismatch to score with it'
          ' anyway.'
      )
    logging.warning(
        'restoring into the fallback model config, as allowed, though %s',
        message,
    )
    return MISMATCH_OVERRIDDEN
