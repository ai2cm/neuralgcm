"""Training checkpoints: when they are saved and preserved, and what they hold.

An experiment directory holds training checkpoints in `train_checkpoints/<step>`
and inference checkpoints (see `inference_checkpoint`) in
`inference_checkpoints/<step>`. Runs from before these names kept training
checkpoints in `checkpoints/<step>`, which a run in such a directory goes on
using, see `train_checkpoint_dir`.

Layout
------

A training checkpoint is an orbax checkpoint of the items

- `params`: the parameters being optimized, as `nnx.State`;
- `ema_params`: the moving average of the parameters, as `nnx.State`;
- `opt_state`: the optimizer state;
- `skipped_steps`: the number of steps skipped as not finite, see
  `training.TrainState.skipped_steps`, in a dict under the same key;
- `normalization_statistics`: the model's normalization statistics, as
  `nnx.State`;
- `model_config`: JSON of the model config, as
  `inference_checkpoint.model_config_record` records it, so that a run
  directory says which model its checkpoints are of.

Arrays of each item are stored under their pytree paths, so that one item,
such as `ema_params`, can be read without the others. Checkpoints written
before items were named hold one item, `default`, of the leaves of the
training state and normalization statistics in order, with no model config,
and those from before `training.TrainState.skipped_steps` lack that leaf;
`restore` reads them all.

A checkpoint is read by its path, with an orbax `Checkpointer`, so that one
copied out of its run's directory, into a directory of any name, reads as
well as one in `train_checkpoints/<step>`, whose path is `step_path`.
Training saves each with custom metadata of the git commit of its code and,
under `STEP`, its step, which `recorded_step` reads; checkpoints saved before
steps were recorded have none.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
import contextlib
import dataclasses
import datetime
import math
import os
import signal
import threading
from typing import Any, Literal

from absl import logging
import dacite
from etils import epath
from flax import nnx
import jax
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import training
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_manager

TRAIN_CHECKPOINTS = 'train_checkpoints'
INFERENCE_CHECKPOINTS = 'inference_checkpoints'
# Directory of the best checkpoints of each criterion, see `BestCriterion`.
BEST_CHECKPOINTS = 'best'
_BEST_TRAIN = 'train_checkpoint'
_BEST_INFERENCE = 'inference_checkpoint'
# Directory of training checkpoints of runs from before `TRAIN_CHECKPOINTS`.
_OLD_TRAIN_CHECKPOINTS = 'checkpoints'

# Items of a training checkpoint, see the module docstring.
_PARAMS = 'params'
_EMA_PARAMS = 'ema_params'
_OPT_STATE = 'opt_state'
_SKIPPED_STEPS = 'skipped_steps'
_STATISTICS = 'normalization_statistics'
_MODEL_CONFIG = 'model_config'
# Keys of the custom metadata of a training checkpoint: the step of training;
# the values of the metrics of the evaluations of that step, if any, by their
# logged keys; and of a best checkpoint, the record of its criterion, value and
# stage, see `BestCriterion.record`.
STEP = 'step'
METRICS = 'metrics'
BEST = 'best'
# The one item of checkpoints from before items were named, orbax's name for
# the item of a single-item checkpoint.
_FLAT = 'default'

# Number of latest checkpoints preserved whatever their steps, so that a run
# can resume from the one before the latest if the latest is unusable.
_LATEST_PRESERVED = 2


@dataclasses.dataclass(frozen=True)
class CheckpointSchedule:
  """Steps at which checkpoints are saved, and which of them are preserved.

  Orbax applies which checkpoints are preserved to every checkpoint in the
  directory, including those of earlier runs. So a checkpoint is preserved
  only while the schedule that preserved it is unchanged: a run resumed with a
  different schedule deletes the checkpoints its own schedule does not
  preserve, which `unpreserved` lists.

  Attributes:
    save_every: Interval in steps between checkpoints.
    save_after_seconds: Seconds after the latest checkpoint from which a
      checkpoint is also saved at the next step, or None to save by steps
      only. With it set, a checkpoint is also saved at the first step offered
      when there is no checkpoint, or when the latest was written longer ago,
      as after resuming. Not saved while an earlier checkpoint is still being
      written.
    preserve_every: Interval in steps between checkpoints preserved besides
      the two latest and the boundaries, if any.
    boundaries: Steps at which a checkpoint is also saved, and preserved: the
      ends of the stages of training.
  """

  save_every: int
  save_after_seconds: int | None
  preserve_every: int | None
  boundaries: tuple[int, ...]

  def preservation_policy(self) -> ocp.checkpoint_managers.PreservationPolicy:
    """Returns the policy deciding which checkpoints are preserved."""
    policies: list[ocp.checkpoint_managers.PreservationPolicy] = [
        ocp.checkpoint_managers.LatestN(_LATEST_PRESERVED),
        ocp.checkpoint_managers.CustomSteps(list(self.boundaries)),
    ]
    if self.preserve_every is not None:
      policies.append(ocp.checkpoint_managers.EveryNSteps(self.preserve_every))
    return ocp.checkpoint_managers.AnyPreservationPolicy(policies)

  def unpreserved(self, steps: Sequence[int]) -> list[int]:
    """Returns those of `steps` this schedule does not preserve.

    These are deleted at the next save, and are there only if a different
    schedule saved and preserved them. The two latest are always preserved at
    first, so they are never returned, although they are deleted as later
    checkpoints are saved if this schedule does not preserve their steps,
    whichever schedule saved them.

    Args:
      steps: Steps of the checkpoints in a directory.
    """
    steps = sorted(steps)
    # Which checkpoints are preserved depends on their steps only.
    infos = [
        checkpoint_manager.CheckpointInfo(step, datetime.datetime.min, None)
        for step in steps
    ]
    preserved = self.preservation_policy().should_preserve(
        infos, context=ocp.checkpoint_managers.PreservationContext()
    )
    return [step for step, keep in zip(steps, preserved) if not keep]

  def save_policy(self) -> ocp.checkpoint_managers.SaveDecisionPolicy:
    """Returns the policy deciding whether a checkpoint is saved at a step.

    Besides the steps of this schedule, a checkpoint is saved when orbax
    detects a preemption, which it does only for multi-process runs
    initialized by `jax.distributed`. `termination_requests` covers
    single-process runs.
    """
    policies: list[ocp.checkpoint_managers.SaveDecisionPolicy] = [
        ocp.checkpoint_managers.FixedIntervalPolicy(self.save_every),
        ocp.checkpoint_managers.SpecificStepsPolicy(list(self.boundaries)),
        ocp.checkpoint_managers.PreemptionCheckpointingPolicy(),
    ]
    if self.save_after_seconds is not None:
      policies.append(
          ocp.checkpoint_managers.ContinuousCheckpointingPolicy(
              minimum_interval_secs=self.save_after_seconds
          )
      )
    return ocp.checkpoint_managers.AnySavePolicy(policies)

  def preserves(self, step: int) -> bool:
    """Returns whether the checkpoint of `step` is preserved for good.

    These are the checkpoints at the boundaries and every `preserve_every`
    steps, rather than those preserved only while they are among the latest.
    """
    if step in self.boundaries:
      return True
    every = self.preserve_every
    return every is not None and step % every == 0

  def manager(self, directory: str) -> ocp.CheckpointManager:
    """Returns the manager of the checkpoints of this schedule in `directory`.

    Its `save` skips the steps `save_policy` does not save, unless forced. It
    saves `save_args` and reads checkpoints of either layout, see `restore`.
    """
    return ocp.CheckpointManager(
        directory,
        item_handlers=_item_handlers(),
        options=ocp.CheckpointManagerOptions(
            save_decision_policy=self.save_policy(),
            preservation_policy=self.preservation_policy(),
        ),
    )


def _item_handlers() -> dict[str, ocp.CheckpointHandler]:
  """Returns handlers of the items of both layouts of training checkpoints."""
  handlers: dict[str, ocp.CheckpointHandler] = {
      name: ocp.StandardCheckpointHandler()
      for name in (
          _PARAMS,
          _EMA_PARAMS,
          _OPT_STATE,
          _SKIPPED_STEPS,
          _STATISTICS,
          _FLAT,
      )
  }
  handlers[_MODEL_CONFIG] = ocp.JsonCheckpointHandler()
  return handlers


def read_only_manager(directory: str) -> ocp.CheckpointManager:
  """Returns a manager reading the training checkpoints in `directory`."""
  return ocp.CheckpointManager(
      directory,
      item_handlers=_item_handlers(),
      options=ocp.CheckpointManagerOptions(read_only=True),
  )


def step_path(checkpoints: ocp.CheckpointManager, step: int) -> str:
  """Returns the path of the training checkpoint of `step` of a manager."""
  return os.path.join(str(checkpoints.directory), str(step))


def _checkpointer() -> ocp.Checkpointer:
  """Returns a checkpointer of one training checkpoint, of either layout."""
  # Typed as Any as pyrefly would match the unpacked handlers to the other
  # keyword parameters of `CompositeCheckpointHandler`, not just to its
  # `**items_and_handlers`.
  handlers: dict[str, Any] = _item_handlers()
  return ocp.Checkpointer(ocp.CompositeCheckpointHandler(**handlers))


def _item_metadata(path: str) -> Mapping[str, Any]:
  """Returns the metadata of the items of the training checkpoint `path`.

  Raises:
    ValueError: If there is no checkpoint at `path`.
  """
  if not epath.Path(path).is_dir():
    raise ValueError(f'There is no training checkpoint at {path}.')
  with _checkpointer() as checkpointer:
    return checkpointer.metadata(path).item_metadata


def _restore_items(path: str, **items: ocp.args.CheckpointArgs) -> Any:
  """Returns the items of the training checkpoint `path` that `items` name."""
  with _checkpointer() as checkpointer:
    return checkpointer.restore(path, args=ocp.args.Composite(**items))


def custom_metadata(path: str) -> Mapping[str, Any]:
  """Returns the custom metadata saved with the training checkpoint `path`.

  Training saves its checkpoints with the git commit of the code (see
  `provenance.CodeVersion.metadata`) and, since it began to, their step
  under `STEP`.
  """
  with _checkpointer() as checkpointer:
    return checkpointer.metadata(path).custom_metadata or {}


def recorded_step(path: str) -> int | None:
  """Returns the step the training checkpoint `path` records, if any.

  This is the step of training at which it was saved, whatever the name of
  its directory, as for a checkpoint copied elsewhere. Checkpoints saved
  before steps were recorded have none.
  """
  step = custom_metadata(path).get(STEP)
  return None if step is None else int(step)


def train_checkpoint_dir(experiment_dir: str) -> str:
  """Returns the directory of training checkpoints of an experiment directory.

  This is `train_checkpoints` in it, unless it has the `checkpoints` directory
  of a run from before that name and no `train_checkpoints`: then a run goes
  on using `checkpoints`, which is deprecated, so that it resumes from its
  checkpoints.

  Raises:
    ValueError: If the experiment directory has both, which no run makes.
  """
  new = os.path.join(experiment_dir, TRAIN_CHECKPOINTS)
  old = os.path.join(experiment_dir, _OLD_TRAIN_CHECKPOINTS)
  if not epath.Path(old).exists():
    return new
  if epath.Path(new).exists():
    raise ValueError(
        f'{experiment_dir} has training checkpoints in both {new} and {old}.'
        f' Remove or rename {old}, which is the deprecated name of {new}.'
    )
  logging.warning(
      'Using the training checkpoints in %s, the deprecated name of the'
      ' directory now named %s. Runs in new experiment directories use %s.',
      old,
      TRAIN_CHECKPOINTS,
      TRAIN_CHECKPOINTS,
  )
  return old


def inference_checkpoint_dir(experiment_dir: str) -> str:
  """Returns the directory of inference checkpoints of an experiment."""
  return os.path.join(experiment_dir, INFERENCE_CHECKPOINTS)


def save_inference_checkpoint(
    path: str,
    config: model_lib.ModelConfig,
    model_data: model_data_lib.ModelData,
    model: model_lib.Model,
    ema_params: nnx.State,
    custom_metadata: Mapping[str, Any],
) -> None:
  """Saves an inference checkpoint to `path`, if missing.

  Nothing is saved if `path` exists: a checkpoint of a step never changes,
  and orbax writes it to a temporary directory first, so one that exists is
  whole. Nor in a run of several processes, with a warning:
  `inference_checkpoint.save` supports single-process runs only.

  Args:
    path: Path of the checkpoint, such as `<step>` in the directory
      `inference_checkpoint_dir`.
    config: Config of `model`.
    model_data: Data `model` was built from.
    model: The model, whose normalization statistics and other constants are
      saved.
    ema_params: The moving average of the parameters, saved as the model's
      parameters.
    custom_metadata: Custom metadata saved with the checkpoint, such as the
      git commit of the code and the step of training.
  """
  if epath.Path(path).exists():
    return
  if jax.process_count() > 1:
    logging.warning(
        'Not saving the inference checkpoint %s: saving one from a run of'
        ' several processes is not supported.',
        path,
    )
    return
  epath.Path(path).parent.mkdir(parents=True, exist_ok=True)
  inference_checkpoint.save(
      path, config, model_data, model, ema_params, custom_metadata
  )
  logging.info('Saved the inference checkpoint %s.', path)


def save(
    path: str,
    args: ocp.args.Composite,
    custom_metadata: Mapping[str, Any],
) -> None:
  """Saves a training checkpoint to `path`, which must not exist.

  This is for a checkpoint outside the directories of the checkpoint
  managers of training, such as a best checkpoint.

  Args:
    path: Path of the checkpoint.
    args: Items of the checkpoint, see `save_args`.
    custom_metadata: Custom metadata saved with the checkpoint, see
      `custom_metadata`.
  """
  with _checkpointer() as checkpointer:
    checkpointer.save(path, args, custom_metadata=dict(custom_metadata))


@dataclasses.dataclass(frozen=True)
class BestCriterion:
  """A metric of evaluations by which a run keeps its best checkpoints.

  Training keeps, for each criterion, the training and inference
  checkpoints of the step whose evaluation gave the best value of the
  metric so far, see `best_checkpoint_dir`.

  Attributes:
    name: Name of the criterion, the name of the directory of its
      checkpoints.
    metric: Key of the metric, as it is logged, such as
      `eval_ema/<evaluation name>.<data key>.rmse_P500_24h/temperature`.
    mode: Whether lower (`min`) or higher (`max`) values are better.
  """

  name: str
  metric: str
  mode: Literal['min', 'max']

  def improves(self, value: float, best: float | None) -> bool:
    """Returns whether `value` is better than `best`, the best so far if any.

    Values that are not finite are never better.
    """
    if not math.isfinite(value):
      return False
    if best is None:
      return True
    return value < best if self.mode == 'min' else value > best

  def record(self, value: float, stage: int) -> dict[str, Any]:
    """Returns the record of `value` of the metric, see `BEST`.

    Args:
      value: Value of the metric.
      stage: Index of the stage of training whose evaluation gave `value`,
        since best values are compared within a stage only.
    """
    return {
        'criterion': self.name,
        'metric': self.metric,
        'mode': self.mode,
        'value': value,
        'stage': stage,
    }


def best_checkpoint_dir(experiment_dir: str, criterion: BestCriterion) -> str:
  """Returns the directory of the best checkpoints of `criterion`.

  It holds the training checkpoint `train_checkpoint` and the inference
  checkpoint `inference_checkpoint` of the step with the best value of the
  criterion's metric, see `replace_best`.
  """
  return os.path.join(experiment_dir, BEST_CHECKPOINTS, criterion.name)


def best_train_checkpoint(directory: str) -> str:
  """Returns the path of the training checkpoint of a best directory."""
  return os.path.join(directory, _BEST_TRAIN)


def best_inference_checkpoint(directory: str) -> str:
  """Returns the path of the inference checkpoint of a best directory."""
  return os.path.join(directory, _BEST_INFERENCE)


def _staged(directory: str) -> str:
  """Returns the sibling of `directory` that replacing checkpoints writes."""
  return directory + '.new'


def _replaced(directory: str) -> str:
  """Returns the sibling `directory` moves to while it is replaced."""
  return directory + '.old'


def _on_primary_host(name: str, action: Callable[[], None]) -> None:
  """Runs `action` on the first process only, which the others wait for."""
  if jax.process_index() == 0:
    action()
  ocp.multihost.sync_global_processes(name)


def _finish_replacing(directory: str) -> None:
  """Finishes replacing the checkpoints of `directory`, if interrupted.

  The staged checkpoints replace those of `directory` if whole, which they
  are once their training checkpoint, written last, is there. Otherwise they
  are deleted. See `replace_best`.
  """
  staged = epath.Path(_staged(directory))
  replaced = epath.Path(_replaced(directory))
  current = epath.Path(directory)
  if epath.Path(best_train_checkpoint(str(staged))).exists():
    if current.exists():
      current.rename(replaced)
    staged.rename(current)
  elif staged.exists():
    staged.rmtree()
  if replaced.exists():
    replaced.rmtree()


def replace_best(directory: str, write: Callable[[str], None]) -> None:
  """Replaces the best checkpoints of `directory` with those `write` writes.

  `write` is called on every process with the path of an empty sibling of
  `directory`, to which it writes the inference checkpoint and then the
  training checkpoint. Once both are written, the sibling is swapped in for
  `directory` by renaming, so that `directory` always holds the checkpoints
  of one step. A run interrupted partway finishes or undoes the swap when it
  next reads the directory, see `best_value`. Renaming a directory is atomic
  on local and network file systems, but not on object stores such as GCS,
  where an interrupted swap may lose the checkpoints being replaced.

  Args:
    directory: Directory of the best checkpoints of a criterion, see
      `best_checkpoint_dir`.
    write: Writes the checkpoints to the directory it is given, the training
      checkpoint last.
  """
  staged = epath.Path(_staged(directory))

  def clear():
    if staged.exists():
      staged.rmtree()
    staged.parent.mkdir(parents=True, exist_ok=True)

  _on_primary_host(f'neuralgcm_plus_best_clear:{directory}', clear)
  write(str(staged))
  _on_primary_host(
      f'neuralgcm_plus_best_swap:{directory}',
      lambda: _finish_replacing(directory),
  )


def best_value(
    directory: str, criterion: BestCriterion, stage: int
) -> float | None:
  """Returns the value of the metric of the best checkpoints of `stage`, if any.

  This is the value recorded with the training checkpoint of `directory`,
  after finishing a replacement of its checkpoints that was interrupted.
  None if there is none, if its record is of another metric or mode, as
  after changing a criterion's config, or if it is of another stage of
  training: then the next evaluation replaces it.

  Args:
    directory: Directory of the best checkpoints of `criterion`.
    criterion: The criterion.
    stage: Index of the current stage of training.
  """
  _on_primary_host(
      f'neuralgcm_plus_best_recover:{directory}',
      lambda: _finish_replacing(directory),
  )
  path = best_train_checkpoint(directory)
  if not epath.Path(path).exists():
    return None
  record = custom_metadata(path).get(BEST) or {}
  if (record.get('metric'), record.get('mode')) != (
      criterion.metric,
      criterion.mode,
  ):
    logging.warning(
        'The best checkpoints in %s are not of the metric %s and mode %s of'
        ' the criterion %s, so the next evaluation of it replaces them.',
        directory,
        criterion.metric,
        criterion.mode,
        criterion.name,
    )
    return None
  if record.get('stage') != stage:
    logging.info(
        'The best checkpoints in %s are of stage %s, not of the current stage'
        ' %d, so the next evaluation replaces them.',
        directory,
        record.get('stage'),
        stage,
    )
    return None
  return float(record['value'])


def save_args(
    state: training.TrainState,
    statistics: nnx.State,
    model_config: model_lib.ModelConfig,
) -> ocp.args.Composite:
  """Returns the arguments saving a training checkpoint.

  Args:
    state: The training state.
    statistics: The model's normalization statistics.
    model_config: Config of the model.
  """
  return ocp.args.Composite(**{
      _PARAMS: ocp.args.StandardSave(state.params),
      _EMA_PARAMS: ocp.args.StandardSave(state.ema_params),
      _OPT_STATE: ocp.args.StandardSave(state.opt_state),
      _SKIPPED_STEPS: ocp.args.StandardSave(_skipped_steps(state)),
      _STATISTICS: ocp.args.StandardSave(statistics),
      _MODEL_CONFIG: ocp.args.JsonSave(
          inference_checkpoint.model_config_record(model_config)
      ),
  })


def _skipped_steps(state: training.TrainState) -> dict[str, Any]:
  """Returns the item of the count of skipped steps of `state`.

  The count is a scalar, which orbax saves as a standard item only within a
  tree, so it is in a dict.
  """
  return {_SKIPPED_STEPS: state.skipped_steps}


def restore(
    path: str,
    state: training.TrainState,
    statistics: nnx.State,
) -> tuple[training.TrainState, nnx.State]:
  """Returns the training state and statistics of the checkpoint `path`.

  Reads checkpoints of both layouts, see the module docstring.

  Args:
    path: Path of the checkpoint, such as `step_path` of a manager's step.
    state: Training state of the structure and shardings restored.
    statistics: Normalization statistics of the structure and shardings
      restored.
  """
  if _FLAT in _item_metadata(path).keys():
    return _restore_flat(path, state, statistics)
  restored = _restore_items(
      path,
      **{
          _PARAMS: ocp.args.StandardRestore(state.params),
          _EMA_PARAMS: ocp.args.StandardRestore(state.ema_params),
          _OPT_STATE: ocp.args.StandardRestore(state.opt_state),
          _SKIPPED_STEPS: ocp.args.StandardRestore(_skipped_steps(state)),
          _STATISTICS: ocp.args.StandardRestore(statistics),
      },
  )
  return (
      training.TrainState(
          params=restored[_PARAMS],
          opt_state=restored[_OPT_STATE],
          ema_params=restored[_EMA_PARAMS],
          skipped_steps=restored[_SKIPPED_STEPS][_SKIPPED_STEPS],
      ),
      restored[_STATISTICS],
  )


def _flat_metadata(path: str) -> list[Any]:
  """Returns the metadata of the arrays of a checkpoint of the flat layout."""
  return list(_item_metadata(path)[_FLAT].tree)


def _check_flat_shapes(
    saved: Sequence[Any],
    leaves: Sequence[Any],
    path: str,
    what: str,
) -> None:
  """Raises unless `leaves` have the shapes of the arrays `saved`.

  Orbax restores an array of another shape than its target's without an
  error, and checkpoints of the flat layout record no model config, so this
  is what tells that one is of another model or optimizer.
  """
  if len(saved) != len(leaves):
    raise ValueError(
        f'The training checkpoint {path} has {len(saved)} arrays, which do not'
        f' match the {len(leaves)} of {what}.'
    )
  for i, (metadata, leaf) in enumerate(zip(saved, leaves)):
    if tuple(metadata.shape) != tuple(leaf.shape):
      raise ValueError(
          f'Array {i} of the training checkpoint {path} has shape'
          f' {tuple(metadata.shape)}, not the {tuple(leaf.shape)} of {what}.'
      )


def _restore_flat(
    path: str,
    state: training.TrainState,
    statistics: nnx.State,
) -> tuple[training.TrainState, nnx.State]:
  """Returns the training state and statistics of a flat-layout checkpoint.

  The checkpoint holds the leaves of the training state and of the
  normalization statistics, restored into the structure of `state` and
  `statistics`. Checkpoints from before `TrainState.skipped_steps` restore
  with none skipped.
  """
  saved = _flat_metadata(path)
  current = (state, statistics)
  without_skipped = (
      (state.params, state.opt_state, state.ema_params),
      statistics,
  )
  has_skipped = len(saved) != len(jax.tree.leaves(without_skipped))
  tree = current if has_skipped else without_skipped
  leaves = jax.tree.leaves(tree)
  _check_flat_shapes(saved, leaves, path, 'the training state and statistics')
  arrays = _restore_items(path, **{_FLAT: ocp.args.StandardRestore(leaves)})[
      _FLAT
  ]
  if has_skipped:
    return jax.tree.unflatten(jax.tree.structure(current), arrays)
  (params, opt_state, ema_params), statistics = jax.tree.unflatten(
      jax.tree.structure(without_skipped), arrays
  )
  return (
      training.TrainState(params, opt_state, ema_params, state.skipped_steps),
      statistics,
  )


def restore_ema_params(
    path: str,
    ema_params: nnx.State,
    statistics: nnx.State,
) -> tuple[nnx.State, nnx.State]:
  """Returns the moving average of parameters and statistics of `path`.

  Only those items are read, except from checkpoints of the flat layout (see
  the module docstring), which are read in full. Their arrays are the leaves
  of the parameters, the optimizer state, the moving average and the
  statistics, in order, so the optimizer state is told apart by counting the
  others, and need not be of the structure of any current optimizer: the
  parameters and moving average have the structure of `ema_params`. Runs that
  count skipped steps saved the count after the moving average. It is told
  by being an integer scalar, which no parameter is, and is not returned.

  Args:
    path: Path of the checkpoint, such as `step_path` of a manager's step.
    ema_params: Moving average of parameters of the structure and shardings
      restored.
    statistics: Normalization statistics of the structure and shardings
      restored.

  Raises:
    ValueError: If a checkpoint of the flat layout has too few arrays, or
      arrays of other shapes than those of `ema_params` and `statistics`.
  """
  if _FLAT in _item_metadata(path).keys():
    saved = _flat_metadata(path)
    params = jax.tree.leaves(ema_params)
    stats = jax.tree.leaves(statistics)
    stats_start = len(saved) - len(stats)
    skipped_steps = [
        np.empty(m.shape, m.dtype)
        for m in saved[max(stats_start - 1, 0) : max(stats_start, 0)]
        if not m.shape and np.issubdtype(m.dtype, np.integer)
    ]
    ema_start = stats_start - len(skipped_steps) - len(params)
    opt_count = ema_start - len(params)
    if opt_count < 0:
      raise ValueError(
          f'The training checkpoint {path} has {len(saved)} arrays, fewer than'
          f' the {2 * len(params) + len(stats)} of two copies of the parameters'
          ' and the statistics.'
      )
    # The optimizer state and the count of skipped steps are read to host
    # memory and dropped.
    opt_state = [
        np.empty(m.shape, m.dtype) for m in saved[len(params) : ema_start]
    ]
    leaves = [*params, *opt_state, *params, *skipped_steps, *stats]
    _check_flat_shapes(
        saved,
        leaves,
        path,
        'the parameters, an optimizer state, the parameters, a count of'
        ' skipped steps if any, and statistics',
    )
    restored = _restore_items(
        path, **{_FLAT: ocp.args.StandardRestore(leaves)}
    )[_FLAT]
    return (
        jax.tree.unflatten(
            jax.tree.structure(ema_params),
            restored[ema_start : ema_start + len(params)],
        ),
        jax.tree.unflatten(
            jax.tree.structure(statistics), restored[stats_start:]
        ),
    )
  restored = _restore_items(
      path,
      **{
          _EMA_PARAMS: ocp.args.StandardRestore(ema_params),
          _STATISTICS: ocp.args.StandardRestore(statistics),
      },
  )
  return restored[_EMA_PARAMS], restored[_STATISTICS]


def model_config_record(path: str) -> dict[str, Any] | None:
  """Returns the model config the training checkpoint `path` records, if any.

  Checkpoints from before items were named record none. See
  `inference_checkpoint.model_config_record`.

  Raises:
    ValueError: If there is no checkpoint at `path`.
  """
  if _MODEL_CONFIG not in _item_metadata(path).keys():
    return None
  return _restore_items(path, **{_MODEL_CONFIG: ocp.args.JsonRestore()})[
      _MODEL_CONFIG
  ]


def _differences(saved: Any, current: Any, path: str) -> list[str]:
  """Returns the dotted paths of the entries of two JSON values that differ."""
  # Records are JSON: dicts are compared by key, other values as a whole.
  if isinstance(saved, dict) and isinstance(current, dict):
    return [
        difference
        for key in sorted(saved.keys() | current.keys())
        for difference in _differences(
            saved.get(key), current.get(key), f'{path}{key}.'
        )
    ]
  return [] if saved == current else [path.rstrip('.') or '(all)']


def check_model_config(
    record: Mapping[str, Any],
    config: model_lib.ModelConfig,
    name: str,
    remedy: str,
) -> None:
  """Raises if a recorded model config describes another model than `config`.

  Every field of the config but `remat` describes the model, so any other
  difference fails: training from the checkpoint would train a model other
  than the one whose parameters it holds. Fields added since the record was
  written are compared at their defaults, which by the compatibility rules of
  `inference_checkpoint` reproduce the model of the record. A record of an
  older format version than the code's is not compared, with a warning, as
  migrating it would need the arrays of an inference checkpoint.

  Args:
    record: The record, see `inference_checkpoint.model_config_record`.
    config: The config of the model being trained.
    name: Name of the checkpoint, for messages.
    remedy: What to do if the configs differ, ending the message.

  Raises:
    ValueError: If the configs differ, or the record is of a newer format
      version or cannot be read as a config.
  """
  version = record.get('format_version')
  if version in range(inference_checkpoint.FORMAT_VERSION):
    logging.warning(
        'The model config of the training checkpoint %s is of format version'
        " %d, older than this code's %d, and is not compared with the"
        ' current one.',
        name,
        version,
        inference_checkpoint.FORMAT_VERSION,
    )
    return
  try:
    saved = inference_checkpoint.model_config_from_record(record, config.remat)
  except (ValueError, dacite.DaciteError) as e:
    raise ValueError(
        f'The model config the training checkpoint {name} records cannot be'
        f' read by this code: {e}'
    ) from e
  if differences := _differences(
      inference_checkpoint.model_config_record(saved)['model'],
      inference_checkpoint.model_config_record(config)['model'],
      '',
  ):
    raise ValueError(
        'The model config differs from that of the training checkpoint'
        f' {name}, at {differences}, so the run would train its parameters as'
        f' those of another model. {remedy}'
    )


def check_latest_model_config(
    directory: str, config: model_lib.ModelConfig
) -> None:
  """Checks the model config of the latest training checkpoint in `directory`.

  This is the checkpoint a run resumes from. See `check_model_config`; a
  checkpoint without a record, or no checkpoint, passes.
  """
  if not epath.Path(directory).is_dir():
    return
  with read_only_manager(directory) as checkpoints:
    step = checkpoints.latest_step()
    if step is None:
      return
    path = step_path(checkpoints, step)
  record = model_config_record(path)
  if record is not None:
    check_model_config(
        record,
        config,
        path,
        'Use the model config of the checkpoint, or another experiment_dir to'
        ' train a new model.',
    )


def has_checkpoints(directory: str) -> bool:
  """Returns whether `directory` holds a training checkpoint."""
  if not epath.Path(directory).is_dir():
    return False
  with read_only_manager(directory) as checkpoints:
    return checkpoints.latest_step() is not None


def checkpoint_step(
    checkpoints: ocp.CheckpointManager, step: int | None
) -> int:
  """Returns `step`, or the latest step if None, checking it is saved.

  Args:
    checkpoints: Manager of the checkpoints.
    step: Step of a checkpoint, or None for the latest.

  Raises:
    ValueError: If there is no checkpoint of `step`, or none at all.
  """
  steps = checkpoints.all_steps()
  if not steps:
    raise ValueError(f'{checkpoints.directory} has no training checkpoints.')
  if step is None:
    return max(steps)
  if step not in steps:
    raise ValueError(
        f'{checkpoints.directory} has no training checkpoint of step {step},'
        f' only of steps {sorted(steps)}.'
    )
  return step


class TrainingInterrupted(Exception):
  """Training stopped before its last step, on a request to terminate."""


@contextlib.contextmanager
def termination_requests() -> Generator[Callable[[], bool]]:
  """Yields a function telling whether SIGTERM asked the process to terminate.

  Within the context, the first SIGTERM is recorded rather than ending the
  process, so that training can save a checkpoint and stop at its next step.
  Cluster managers commonly send SIGTERM some time before they kill a
  preempted job. A second SIGTERM goes to the previous handler, by default
  ending the process, so that a run stuck before its next step, such as in
  compilation or a long evaluation, can still be stopped. The previous
  handler is restored on exit.

  This is for single-process training. In three cases SIGTERM is left to its
  current handler and the function always returns False. The first is a
  multi-process run initialized by `jax.distributed`. Such a run has jax's
  preemption notifier, which orbax's `PreemptionCheckpointingPolicy` follows
  and which a handler here would replace. The second is a current handler
  installed other than from Python, which Python cannot restore. The third is
  a thread other than the main one, where Python cannot handle signals.
  """
  requested = False

  def is_requested() -> bool:
    return requested

  previous = signal.getsignal(signal.SIGTERM)
  if (
      jax.process_count() > 1
      or previous is None
      or threading.current_thread() is not threading.main_thread()
  ):
    yield is_requested
    return

  def handle(signum, frame):
    # Python runs this in the main thread between bytecodes, possibly while
    # the main thread holds a lock, so it takes none.
    del signum, frame
    nonlocal requested
    requested = True
    signal.signal(signal.SIGTERM, previous)

  signal.signal(signal.SIGTERM, handle)
  try:
    yield is_requested
  finally:
    signal.signal(signal.SIGTERM, previous)
