"""Tests of the schedules of checkpoints of training."""

import os

from absl.testing import absltest
from neuralgcm.plus import checkpointing
import numpy as np
import orbax.checkpoint as ocp


def _schedule(
    save_every: int, preserve_every: int | None = None
) -> checkpointing.CheckpointSchedule:
  """Returns a schedule saving every `save_every` steps."""
  return checkpointing.CheckpointSchedule(
      save_every=save_every, preserve_every=preserve_every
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

  def test_forced_save_is_off_schedule(self):
    schedule = _schedule(2)
    directory = self.create_tempdir().full_path
    with schedule.manager(directory) as manager:
      args = ocp.args.StandardSave([np.zeros(1)])
      self.assertFalse(manager.save(3, args=args))
      self.assertTrue(manager.save(3, args=args, force=True))
      manager.wait_until_finished()
    self.assertEqual(os.listdir(directory), ['3'])


if __name__ == '__main__':
  absltest.main()
