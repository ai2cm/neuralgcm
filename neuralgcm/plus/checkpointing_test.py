"""Tests of training checkpoints: their schedules, directories and layout."""

import contextlib
import dataclasses
import datetime
import os
import shutil
import signal
import threading
from unittest import mock

from absl.testing import absltest
import dacite
from etils import epath
from etils.epath import backend as epath_backend
from flax import nnx
from fsspec.implementations import memory
import jax
import jax.numpy as jnp
from neuralgcm.plus import checkpointing
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_manager
from orbax.checkpoint import options as ocp_options

_START = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


def _at(step: int, seconds: float) -> checkpoint_manager.CheckpointInfo:
  """Returns a checkpoint of `step` taken `seconds` after `_START`."""
  return checkpoint_manager.CheckpointInfo(
      step, _START + datetime.timedelta(seconds=seconds), None
  )


def _saves(
    schedule: checkpointing.CheckpointSchedule,
    step: checkpoint_manager.CheckpointInfo,
    previous: list[checkpoint_manager.CheckpointInfo],
    saving: bool = False,
    preempted: bool = False,
) -> bool:
  """Returns whether `schedule` saves a checkpoint at `step`.

  Args:
    schedule: The schedule.
    step: Step and time of the decision.
    previous: Checkpoints saved before.
    saving: Whether an earlier checkpoint is still being written.
    preempted: Whether orbax has detected a preemption.
  """
  context = ocp.checkpoint_managers.DecisionContext(
      is_saving_in_progress=saving,
      in_progress_step=previous[-1].step if saving else None,
      reached_preemption=preempted,
      multiprocessing_options=ocp_options.MultiprocessingOptions(),
      cancel_in_progress_save=lambda: None,
  )
  return schedule.save_policy().should_save(step, previous, context=context)


def _schedule(
    save_every: int,
    preserve_every: int | None = None,
    boundaries: tuple[int, ...] = (),
    save_after_seconds: int | None = None,
) -> checkpointing.CheckpointSchedule:
  """Returns a schedule saving every `save_every` steps."""
  return checkpointing.CheckpointSchedule(
      save_every=save_every,
      save_after_seconds=save_after_seconds,
      preserve_every=preserve_every,
      boundaries=boundaries,
  )


def _checkpoint_steps(
    directory: str,
    schedule: checkpointing.CheckpointSchedule,
    steps: int,
    start: int = 0,
) -> list[int]:
  """Returns the steps of the checkpoints left by a run of `steps` steps.

  Args:
    directory: Directory of the checkpoints.
    schedule: Schedule of the run.
    steps: Last step of the run.
    start: Step the run resumes from, after which it offers every step to the
      manager to save.
  """
  with schedule.manager(directory) as manager:
    for step in range(start + 1, steps + 1):
      args = ocp.args.Composite(params=ocp.args.StandardSave([np.zeros(1)]))
      manager.save(step, args=args)
    manager.wait_until_finished()
  return sorted(int(name) for name in os.listdir(directory))


@contextlib.contextmanager
def _handler(handler):
  """Handles SIGTERM by `handler` within the context."""
  previous = signal.signal(signal.SIGTERM, handler)
  try:
    yield
  finally:
    signal.signal(signal.SIGTERM, previous)


class CheckpointScheduleTest(absltest.TestCase):

  def test_keeps_the_two_latest_checkpoints(self):
    schedule = _schedule(2)
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 9)
    self.assertEqual(steps, [6, 8])

  def test_preserves_checkpoints_every_preserve_every(self):
    schedule = _schedule(2, preserve_every=4)
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 14)
    # Those every 4 steps, and the two latest.
    self.assertEqual(steps, [4, 8, 12, 14])

  def test_saves_and_preserves_checkpoints_at_boundaries(self):
    schedule = _schedule(4, boundaries=(3, 9))
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 13)
    # The boundaries, and the two latest of the checkpoints of steps 3, 4, 8,
    # 9 and 12.
    self.assertEqual(steps, [3, 9, 12])

  def test_unpreserved_lists_the_checkpoints_a_changed_schedule_deletes(self):
    directory = self.create_tempdir().full_path
    preserved_every_4 = _schedule(2, preserve_every=4)
    steps = _checkpoint_steps(directory, preserved_every_4, 9)
    self.assertEqual(steps, [4, 6, 8])
    self.assertEmpty(preserved_every_4.unpreserved(steps))
    # A run resumed with a schedule keeping the two latest only.
    latest_only = _schedule(2)
    self.assertEqual(latest_only.unpreserved(steps), [4])
    steps = _checkpoint_steps(directory, latest_only, 10, start=9)
    self.assertEqual(steps, [8, 10])

  def test_preserves_for_good_the_boundaries_and_every_preserve_every(self):
    schedule = _schedule(2, preserve_every=4, boundaries=(3, 9))
    preserved = [step for step in range(1, 13) if schedule.preserves(step)]
    self.assertEqual(preserved, [3, 4, 8, 9, 12])
    self.assertFalse(_schedule(2).preserves(4))

  def test_saves_once_save_after_seconds_have_passed(self):
    schedule = _schedule(100, save_after_seconds=1000)
    previous = [_at(5, seconds=0)]
    self.assertFalse(_saves(schedule, _at(7, seconds=999), previous))
    self.assertTrue(_saves(schedule, _at(7, seconds=1000), previous))
    with self.subTest('not_while_saving'):
      late = _at(7, seconds=5000)
      self.assertFalse(_saves(schedule, late, previous, saving=True))
    with self.subTest('at_the_first_step_without_checkpoints'):
      self.assertTrue(_saves(schedule, _at(1, seconds=1), []))
    with self.subTest('by_steps_whatever_the_time'):
      self.assertTrue(_saves(schedule, _at(100, seconds=1), previous))

  def test_saves_by_steps_only_without_save_after_seconds(self):
    schedule = _schedule(100)
    previous = [_at(5, seconds=0)]
    self.assertFalse(_saves(schedule, _at(7, seconds=1e9), previous))
    self.assertFalse(_saves(schedule, _at(1, seconds=1), []))

  def test_saves_on_preemption(self):
    schedule = _schedule(100)
    previous = [_at(5, seconds=0)]
    step = _at(7, seconds=1)
    self.assertTrue(_saves(schedule, step, previous, preempted=True))


@contextlib.contextmanager
def _in_memory_gcs():
  """Serves `gs://` paths from an empty filesystem in memory, not from GCS.

  Only for paths read through `etils.epath`: orbax reads and writes the arrays
  of a checkpoint with tensorstore, which would still go to GCS.
  """
  filesystem = memory.MemoryFileSystem(skip_instance_cache=True)
  # fsspec keeps these on the class, shared by every instance.
  filesystem.store = {}
  filesystem.pseudo_dirs = ['']
  with mock.patch.object(
      epath_backend.fsspec_backend, 'fs', return_value=filesystem
  ):
    yield


class TrainCheckpointDirTest(absltest.TestCase):

  def test_is_train_checkpoints(self):
    root = self.create_tempdir().full_path
    self.assertEqual(
        checkpointing.train_checkpoint_dir(root),
        os.path.join(root, 'train_checkpoints'),
    )

  def test_is_the_checkpoints_directory_of_an_older_run(self):
    root = self.create_tempdir()
    old = root.mkdir('checkpoints').full_path
    with self.assertLogs(level='WARNING') as logs:
      self.assertEqual(checkpointing.train_checkpoint_dir(root.full_path), old)
    self.assertIn('deprecated', logs.output[0])

  def test_raises_with_both_directories(self):
    root = self.create_tempdir()
    root.mkdir('checkpoints')
    root.mkdir('train_checkpoints')
    with self.assertRaisesRegex(ValueError, 'both'):
      checkpointing.train_checkpoint_dir(root.full_path)

  def test_is_the_checkpoints_directory_of_an_older_run_in_a_bucket(self):
    root = 'gs://bucket/run'
    old = f'{root}/checkpoints'
    with _in_memory_gcs():
      epath.Path(old).mkdir(parents=True)
      self.assertEqual(checkpointing.train_checkpoint_dir(root), old)

  def test_raises_with_both_directories_in_a_bucket(self):
    root = 'gs://bucket/run'
    with _in_memory_gcs():
      epath.Path(f'{root}/checkpoints').mkdir(parents=True)
      epath.Path(f'{root}/train_checkpoints').mkdir(parents=True)
      with self.assertRaisesRegex(ValueError, 'both'):
        checkpointing.train_checkpoint_dir(root)


def _state(value: float) -> tuple[training.TrainState, nnx.State]:
  """Returns a small training state and statistics, from `value`.

  The parameters and their moving average have arrays of the same shape, as
  in training, and other values; the other arrays have shapes of their own.
  """

  def tree(size, offset=0.0):
    return nnx.State({'a': np.full(size, value + offset, np.float32)})

  # The count of skipped steps is a jax scalar, as training's is.
  state = training.TrainState(
      tree(2), (tree(3), tree(4)), tree(2, 0.5), jnp.asarray(value, jnp.int32)
  )
  return state, tree(6)


def _save_flat(
    directory: str,
    step: int,
    state: training.TrainState,
    statistics: nnx.State,
    counts_skipped_steps: bool = True,
) -> None:
  """Saves a checkpoint as runs from before items were named did.

  Args:
    directory: Directory of the checkpoints.
    step: Step of the checkpoint.
    state: The training state.
    statistics: The normalization statistics.
    counts_skipped_steps: Whether the run counted skipped steps, which it
      saved as the last array of the training state.
  """
  if not counts_skipped_steps:
    state = (state.params, state.opt_state, state.ema_params)
  leaves = jax.tree.leaves((state, statistics))
  with ocp.CheckpointManager(directory) as checkpoints:
    checkpoints.save(step, args=ocp.args.StandardSave(leaves))
    checkpoints.wait_until_finished()


def _tiny_model_config(**changes) -> model_lib.ModelConfig:
  return dacite.from_dict(
      model_lib.ModelConfig,
      training_test_utils.tiny_model_config() | changes,
      config=dacite.Config(strict=True),
  )


class LayoutTest(absltest.TestCase):

  def test_restores_what_it_saved_with_named_items(self):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    config = _tiny_model_config()
    with _schedule(1).manager(directory) as checkpoints:
      checkpoints.save(
          1, args=checkpointing.save_args(state, statistics, config)
      )
      checkpoints.wait_until_finished()
    path = os.path.join(directory, '1')
    restored = checkpointing.restore(path, *_state(0.0))
    record = checkpointing.model_config_record(path)
    jax.tree.map(np.testing.assert_array_equal, restored, (state, statistics))
    self.assertEqual(record, inference_checkpoint.model_config_record(config))
    with self.subTest('items_are_read_by_name'):
      template = _state(0.0)[0].ema_params
      with ocp.CheckpointManager(directory) as checkpoints:
        ema_params = checkpoints.restore(
            1,
            args=ocp.args.Composite(
                ema_params=ocp.args.StandardRestore(template)
            ),
        )['ema_params']
      jax.tree.map(np.testing.assert_array_equal, ema_params, state.ema_params)

  def test_restores_a_copy_in_a_directory_of_any_name(self):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    with _schedule(1).manager(directory) as checkpoints:
      checkpoints.save(
          5,
          args=checkpointing.save_args(state, statistics, _tiny_model_config()),
          custom_metadata={checkpointing.STEP: 5},
      )
      checkpoints.wait_until_finished()
      path = checkpointing.step_path(checkpoints, 5)
    copy = os.path.join(self.create_tempdir().full_path, 'best')
    shutil.copytree(path, copy)
    restored = checkpointing.restore(copy, *_state(0.0))
    jax.tree.map(np.testing.assert_array_equal, restored, (state, statistics))
    self.assertEqual(checkpointing.recorded_step(copy), 5)
    with self.subTest('without_a_recorded_step'):
      flat = self.create_tempdir().full_path
      _save_flat(flat, 1, state, statistics)
      self.assertIsNone(checkpointing.recorded_step(os.path.join(flat, '1')))
    with self.subTest('missing'):
      with self.assertRaisesRegex(ValueError, 'no training checkpoint at'):
        checkpointing.restore(copy + '_missing', *_state(0.0))

  def test_restores_the_flat_layout_of_runs_without_skipped_steps(self):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    _save_flat(directory, 1, state, statistics, counts_skipped_steps=False)
    template = _state(0.0)
    restored = checkpointing.restore(os.path.join(directory, '1'), *template)
    # The run resumes with the count of the template.
    expected = dataclasses.replace(
        state, skipped_steps=template[0].skipped_steps
    )
    jax.tree.map(
        np.testing.assert_array_equal, restored, (expected, statistics)
    )

  def test_restores_the_flat_layout_of_older_runs(self):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    _save_flat(directory, 1, state, statistics)
    with _schedule(1).manager(directory) as checkpoints:
      restored = checkpointing.restore(
          checkpointing.step_path(checkpoints, 1), *_state(0.0)
      )
      self.assertIsNone(
          checkpointing.model_config_record(
              checkpointing.step_path(checkpoints, 1)
          )
      )
      # A resumed run saves later checkpoints with named items.
      args = checkpointing.save_args(*_state(2.0), _tiny_model_config())
      checkpoints.save(2, args=args)
      checkpoints.wait_until_finished()
      latest = checkpointing.restore(
          checkpointing.step_path(checkpoints, 2), *_state(0.0)
      )
    jax.tree.map(np.testing.assert_array_equal, restored, (state, statistics))
    jax.tree.map(np.testing.assert_array_equal, latest, _state(2.0))

  def test_restores_the_moving_average_of_parameters_of_both_layouts(self):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    _save_flat(directory, 1, state, statistics)
    with _schedule(1).manager(directory) as checkpoints:
      args = checkpointing.save_args(*_state(2.0), _tiny_model_config())
      checkpoints.save(2, args=args)
      checkpoints.wait_until_finished()
    template, template_statistics = _state(0.0)
    flat = checkpointing.restore_ema_params(
        os.path.join(directory, '1'), template.ema_params, template_statistics
    )
    named = checkpointing.restore_ema_params(
        os.path.join(directory, '2'), template.ema_params, template_statistics
    )
    jax.tree.map(
        np.testing.assert_array_equal, flat, (state.ema_params, statistics)
    )
    latest, latest_statistics = _state(2.0)
    jax.tree.map(
        np.testing.assert_array_equal,
        named,
        (latest.ema_params, latest_statistics),
    )

  def test_restores_the_moving_average_of_a_flat_layout_of_any_optimizer(self):
    # The moving average is told apart from an optimizer state of any number
    # and shapes of arrays, here of three arrays rather than two.
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    opt_state = [
        *jax.tree.leaves(state.opt_state),
        np.arange(7, dtype=np.float32),
    ]
    state = dataclasses.replace(state, opt_state=opt_state)
    _save_flat(directory, 1, state, statistics)
    template, template_statistics = _state(0.0)
    path = os.path.join(directory, '1')
    restored = checkpointing.restore_ema_params(
        path, template.ema_params, template_statistics
    )
    with self.assertRaisesRegex(ValueError, '7 arrays.*the 6'):
      checkpointing.restore(path, template, template_statistics)
    jax.tree.map(
        np.testing.assert_array_equal, restored, (state.ema_params, statistics)
    )

  def test_restores_the_moving_average_of_a_flat_layout_without_skipped_steps(
      self,
  ):
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    _save_flat(directory, 1, state, statistics, counts_skipped_steps=False)
    template, template_statistics = _state(0.0)
    restored = checkpointing.restore_ema_params(
        os.path.join(directory, '1'), template.ema_params, template_statistics
    )
    jax.tree.map(
        np.testing.assert_array_equal, restored, (state.ema_params, statistics)
    )

  def test_flat_layout_of_other_shapes_raises(self):
    # Orbax restores arrays of other shapes than the template's silently.
    directory = self.create_tempdir().full_path
    state, statistics = _state(1.0)
    other = nnx.State({'a': np.ones(7, np.float32)})
    _save_flat(
        directory, 1, dataclasses.replace(state, ema_params=other), statistics
    )
    template, template_statistics = _state(0.0)
    path = os.path.join(directory, '1')
    for restore in (
        lambda: checkpointing.restore(path, template, template_statistics),
        lambda: checkpointing.restore_ema_params(
            path, template.ema_params, template_statistics
        ),
    ):
      with self.assertRaisesRegex(ValueError, r'shape \(7,\), not .*\(2,\)'):
        restore()
    # Three arrays of parameters, twice, and the statistics are more than
    # the checkpoint's six arrays, of which one is the count of skipped
    # steps.
    more = nnx.State({k: np.ones(2, np.float32) for k in 'abc'})
    with self.assertRaisesRegex(ValueError, '6 arrays, fewer than the 7'):
      checkpointing.restore_ema_params(path, more, template_statistics)


_LOWEST = checkpointing.BestCriterion('lowest', 'eval/rmse', 'min')


def _write_best(
    staged: str, value: float, step: int, criterion=_LOWEST, stage: int = 0
) -> None:
  """Writes a best training checkpoint of `value` at `step` to `staged`."""
  state, statistics = _state(value)
  checkpointing.save(
      checkpointing.best_train_checkpoint(staged),
      checkpointing.save_args(state, statistics, _tiny_model_config()),
      {
          checkpointing.STEP: step,
          checkpointing.BEST: criterion.record(value, stage),
      },
  )


class BestCheckpointsTest(absltest.TestCase):

  def _directory(self) -> str:
    return os.path.join(self.create_tempdir().full_path, 'best', 'lowest')

  def _assert_best(self, directory: str, value: float, step: int) -> None:
    """Asserts `directory` alone holds the best checkpoint of `value`."""
    self.assertEqual(checkpointing.best_value(directory, _LOWEST, 0), value)
    path = checkpointing.best_train_checkpoint(directory)
    self.assertEqual(checkpointing.recorded_step(path), step)
    restored, _ = checkpointing.restore(path, *_state(0.0))
    jax.tree.map(np.testing.assert_array_equal, restored, _state(value)[0])
    self.assertEqual(os.listdir(os.path.dirname(directory)), ['lowest'])

  def test_replaces_the_best_checkpoint(self):
    directory = self._directory()
    self.assertIsNone(checkpointing.best_value(directory, _LOWEST, 0))
    checkpointing.replace_best(directory, lambda d: _write_best(d, 2.0, 1))
    self._assert_best(directory, 2.0, 1)
    checkpointing.replace_best(directory, lambda d: _write_best(d, 1.0, 3))
    self._assert_best(directory, 1.0, 3)

  def test_keeps_the_best_checkpoint_if_writing_its_replacement_fails(self):
    directory = self._directory()
    checkpointing.replace_best(directory, lambda d: _write_best(d, 2.0, 1))

    def fail(staged):
      os.makedirs(checkpointing.best_inference_checkpoint(staged))
      raise OSError('No space left on device')

    with self.assertRaises(OSError):
      checkpointing.replace_best(directory, fail)
    self._assert_best(directory, 2.0, 1)

  def test_finishes_a_replacement_interrupted_while_swapping(self):
    directory = self._directory()
    checkpointing.replace_best(directory, lambda d: _write_best(d, 2.0, 1))
    # The class of local paths, which overrides `rename`.
    local = type(epath.Path(directory))
    rename = local.rename

    def interrupted(path, target):
      # Interrupted once the checkpoint is moved away, before its replacement
      # is moved in.
      if str(target) == directory:
        raise KeyboardInterrupt
      return rename(path, target)

    with mock.patch.object(local, 'rename', interrupted):
      with self.assertRaises(KeyboardInterrupt):
        checkpointing.replace_best(directory, lambda d: _write_best(d, 1.0, 3))
    self._assert_best(directory, 1.0, 3)

  def test_ignores_the_checkpoint_of_another_criterion(self):
    directory = self._directory()
    highest = dataclasses.replace(_LOWEST, mode='max')
    checkpointing.replace_best(
        directory, lambda d: _write_best(d, 2.0, 1, highest)
    )
    with self.assertLogs(level='WARNING'):
      self.assertIsNone(checkpointing.best_value(directory, _LOWEST, 0))
    self.assertEqual(checkpointing.best_value(directory, highest, 0), 2.0)

  def test_ignores_the_checkpoint_of_another_stage(self):
    directory = self._directory()
    checkpointing.replace_best(
        directory, lambda d: _write_best(d, 2.0, 1, stage=0)
    )
    self.assertEqual(checkpointing.best_value(directory, _LOWEST, 0), 2.0)
    self.assertIsNone(checkpointing.best_value(directory, _LOWEST, 1))

  def test_improves(self):
    highest = dataclasses.replace(_LOWEST, mode='max')
    self.assertTrue(_LOWEST.improves(1.0, None))
    self.assertTrue(_LOWEST.improves(1.0, 2.0))
    self.assertFalse(_LOWEST.improves(2.0, 2.0))
    self.assertTrue(highest.improves(3.0, 2.0))
    self.assertFalse(highest.improves(1.0, 2.0))
    for value in (float('nan'), float('inf'), float('-inf')):
      with self.subTest(value=value):
        self.assertFalse(_LOWEST.improves(value, None))
        self.assertFalse(highest.improves(value, 2.0))


class CheckpointStepTest(absltest.TestCase):

  def test_returns_the_step_or_the_latest(self):
    directory = self.create_tempdir().full_path
    self.assertFalse(checkpointing.has_checkpoints(directory))
    self.assertFalse(
        checkpointing.has_checkpoints(os.path.join(directory, 'missing'))
    )
    with checkpointing.read_only_manager(directory) as checkpoints:
      with self.assertRaisesRegex(ValueError, 'no training checkpoints'):
        checkpointing.checkpoint_step(checkpoints, None)
    for step in (1, 3):
      _save_flat(directory, step, *_state(1.0))
    self.assertTrue(checkpointing.has_checkpoints(directory))
    with checkpointing.read_only_manager(directory) as checkpoints:
      self.assertEqual(checkpointing.checkpoint_step(checkpoints, None), 3)
      self.assertEqual(checkpointing.checkpoint_step(checkpoints, 1), 1)
      with self.assertRaisesRegex(
          ValueError, r'step 2, only of steps \[1, 3\]'
      ):
        checkpointing.checkpoint_step(checkpoints, 2)


class CheckModelConfigTest(absltest.TestCase):

  def _check(self, record, config=None):
    checkpointing.check_model_config(
        record, config or _tiny_model_config(), 'name', 'Remedy.'
    )

  def test_passes_the_same_config(self):
    self._check(inference_checkpoint.model_config_record(_tiny_model_config()))

  def test_passes_another_rematerialization(self):
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    self._check(record, _tiny_model_config(remat='atmosphere_step'))

  def test_passes_a_record_without_a_field_at_its_default(self):
    # As a record written before the field was added would be.
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    del record['model']['prognostics_data_key']
    self._check(record)

  def test_raises_naming_the_differing_fields(self):
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    other = _tiny_model_config(tracers=['specific_humidity', 'cloud_water'])
    with self.assertRaisesRegex(ValueError, r"differs .*\['tracers'\]"):
      self._check(record, other)
    timesteps = {'timestep': '2h', 'dycore_substeps': 1}
    with self.assertRaisesRegex(ValueError, r"\['timesteps.timestep'\]"):
      self._check(record, _tiny_model_config(timesteps=timesteps))

  def test_raises_for_a_record_it_cannot_read(self):
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    record['model']['unknown_field'] = 1
    with self.assertRaisesRegex(ValueError, 'cannot be read'):
      self._check(record)
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    record['format_version'] = inference_checkpoint.FORMAT_VERSION + 1
    with self.assertRaisesRegex(ValueError, 'cannot be read'):
      self._check(record)

  def test_warns_for_a_record_of_an_older_version(self):
    # A record of the current version, read by code of the next.
    record = inference_checkpoint.model_config_record(_tiny_model_config())
    newer = inference_checkpoint.FORMAT_VERSION + 1
    with (
        mock.patch.object(inference_checkpoint, 'FORMAT_VERSION', newer),
        self.assertLogs(level='WARNING') as logs,
    ):
      self._check(record, _tiny_model_config(tracers=[]))
    self.assertIn('not compared', logs.output[0])


class TerminationRequestsTest(absltest.TestCase):

  def test_first_sigterm_is_recorded_and_the_next_goes_to_the_handler(self):
    handled = []
    self.enter_context(_handler(lambda signum, frame: handled.append(signum)))
    before = signal.getsignal(signal.SIGTERM)
    with checkpointing.termination_requests() as requested:
      self.assertFalse(requested())
      signal.raise_signal(signal.SIGTERM)
      self.assertTrue(requested())
      self.assertEmpty(handled)
      signal.raise_signal(signal.SIGTERM)
      self.assertEqual(handled, [signal.SIGTERM])
    self.assertIs(signal.getsignal(signal.SIGTERM), before)

  def test_restores_the_handler_without_a_request(self):
    before = signal.getsignal(signal.SIGTERM)
    with checkpointing.termination_requests() as requested:
      self.assertIsNot(signal.getsignal(signal.SIGTERM), before)
    self.assertFalse(requested())
    self.assertIs(signal.getsignal(signal.SIGTERM), before)

  def test_leaves_the_handler_outside_the_main_thread(self):
    before = signal.getsignal(signal.SIGTERM)
    seen = []

    def enter():
      with checkpointing.termination_requests() as requested:
        seen.append((requested(), signal.getsignal(signal.SIGTERM)))

    thread = threading.Thread(target=enter)
    thread.start()
    thread.join()
    self.assertEqual(seen, [(False, before)])

  def test_leaves_the_handler_of_a_multi_process_run(self):
    handled = []
    self.enter_context(_handler(lambda signum, frame: handled.append(signum)))
    with mock.patch.object(jax, 'process_count', return_value=2):
      with checkpointing.termination_requests() as requested:
        signal.raise_signal(signal.SIGTERM)
    self.assertFalse(requested())
    self.assertEqual(handled, [signal.SIGTERM])

  def test_leaves_a_handler_installed_other_than_from_python(self):
    # Python reports such a handler, which it cannot restore, as None. One
    # installed from C after Python started is reported as the handler
    # Python last knew of, so a real one cannot be set up here.
    handled = []
    self.enter_context(_handler(lambda signum, frame: handled.append(signum)))
    with mock.patch.object(signal, 'getsignal', return_value=None):
      with checkpointing.termination_requests() as requested:
        signal.raise_signal(signal.SIGTERM)
    self.assertFalse(requested())
    self.assertEqual(handled, [signal.SIGTERM])


if __name__ == '__main__':
  absltest.main()
