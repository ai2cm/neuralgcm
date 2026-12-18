"""Tests of the schedules of checkpoints of training."""

import contextlib
import datetime
import os
import signal
import threading
from unittest import mock

from absl.testing import absltest
import jax
from neuralgcm.plus import checkpointing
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
      manager.save(step, args=ocp.args.StandardSave([np.zeros(1)]))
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
