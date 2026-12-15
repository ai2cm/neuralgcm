"""Tests of the schedules of checkpoints of training."""

import contextlib
import dataclasses
import datetime
import os
import signal
import threading

from absl.testing import absltest
from neuralgcm.plus import checkpointing
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint import options as ocp_options

_START = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


@dataclasses.dataclass
class _Checkpoint:
  """A checkpoint as orbax describes it to a policy.

  Attributes:
    step: Step of the checkpoint.
    time: Time of the checkpoint.
    metrics: Metrics of the checkpoint, which the schedule has none of.
  """

  step: int
  time: datetime.datetime
  metrics: dict | None = None


def _at(step: int, seconds: float) -> _Checkpoint:
  """Returns a checkpoint of `step` taken `seconds` after `_START`."""
  return _Checkpoint(step, _START + datetime.timedelta(seconds=seconds))


def _saves(
    schedule: checkpointing.CheckpointSchedule,
    step: _Checkpoint,
    previous: list[_Checkpoint],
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


def _checkpoint_steps(
    directory: str, schedule: checkpointing.CheckpointSchedule, steps: int
) -> list[int]:
  """Returns the steps of the checkpoints left by a run of `steps` steps."""
  with schedule.manager(directory) as manager:
    for step in range(1, steps + 1):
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
    schedule = checkpointing.CheckpointSchedule(save_every=2)
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 9)
    self.assertEqual(steps, [6, 8])

  def test_keeps_checkpoints_every_keep_every(self):
    schedule = checkpointing.CheckpointSchedule(save_every=2, keep_every=4)
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 14)
    # Those every 4 steps, and the two latest.
    self.assertEqual(steps, [4, 8, 12, 14])

  def test_saves_and_keeps_checkpoints_at_boundaries(self):
    schedule = checkpointing.CheckpointSchedule(save_every=4, boundaries=(3, 9))
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 13)
    # The boundaries, and the two latest of the checkpoints of steps 3, 4, 8,
    # 9 and 12.
    self.assertEqual(steps, [3, 9, 12])

  def test_saves_once_save_after_seconds_have_passed(self):
    schedule = checkpointing.CheckpointSchedule(
        save_every=100, save_after_seconds=1000
    )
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
    schedule = checkpointing.CheckpointSchedule(save_every=100)
    previous = [_at(5, seconds=0)]
    self.assertFalse(_saves(schedule, _at(7, seconds=1e9), previous))
    self.assertFalse(_saves(schedule, _at(1, seconds=1), []))

  def test_saves_on_preemption(self):
    schedule = checkpointing.CheckpointSchedule(save_every=100)
    previous = [_at(5, seconds=0)]
    step = _at(7, seconds=1)
    self.assertTrue(_saves(schedule, step, previous, preempted=True))

  def test_forced_save_is_off_schedule(self):
    schedule = checkpointing.CheckpointSchedule(save_every=2)
    directory = self.create_tempdir().full_path
    with schedule.manager(directory) as manager:
      args = ocp.args.StandardSave([np.zeros(1)])
      self.assertFalse(manager.save(3, args=args))
      self.assertTrue(manager.save(3, args=args, force=True))
      manager.wait_until_finished()
    self.assertEqual(os.listdir(directory), ['3'])


class TerminationRequestsTest(absltest.TestCase):

  def test_sigterm_sets_the_event_and_the_handler_is_restored(self):
    handled = []
    self.enter_context(_handler(lambda signum, frame: handled.append(signum)))
    before = signal.getsignal(signal.SIGTERM)
    with checkpointing.termination_requests() as requested:
      self.assertFalse(requested.is_set())
      signal.raise_signal(signal.SIGTERM)
      self.assertTrue(requested.is_set())
    self.assertEmpty(handled)
    self.assertIs(signal.getsignal(signal.SIGTERM), before)
    signal.raise_signal(signal.SIGTERM)
    self.assertEqual(handled, [signal.SIGTERM])

  def test_leaves_the_handler_outside_the_main_thread(self):
    before = signal.getsignal(signal.SIGTERM)
    seen = []

    def enter():
      with checkpointing.termination_requests() as requested:
        seen.append((requested.is_set(), signal.getsignal(signal.SIGTERM)))

    thread = threading.Thread(target=enter)
    thread.start()
    thread.join()
    self.assertEqual(seen, [(False, before)])


if __name__ == '__main__':
  absltest.main()
