"""Tests of the schedules of checkpoints of training."""

import os

from absl.testing import absltest
from neuralgcm.plus import checkpointing
import numpy as np
import orbax.checkpoint as ocp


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
    schedule = checkpointing.CheckpointSchedule(
        save_every=2, keep_every=None, boundaries=()
    )
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 9)
    self.assertEqual(steps, [6, 8])

  def test_keeps_checkpoints_every_keep_every(self):
    schedule = checkpointing.CheckpointSchedule(
        save_every=2, keep_every=4, boundaries=()
    )
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 14)
    # Those every 4 steps, and the two latest.
    self.assertEqual(steps, [4, 8, 12, 14])

  def test_saves_and_keeps_checkpoints_at_boundaries(self):
    schedule = checkpointing.CheckpointSchedule(
        save_every=4, keep_every=None, boundaries=(3, 9)
    )
    steps = _checkpoint_steps(self.create_tempdir().full_path, schedule, 13)
    # The boundaries, and the two latest of the checkpoints of steps 3, 4, 8,
    # 9 and 12.
    self.assertEqual(steps, [3, 9, 12])

  def test_unkept_lists_the_checkpoints_a_changed_schedule_deletes(self):
    directory = self.create_tempdir().full_path
    kept_every_4 = checkpointing.CheckpointSchedule(
        save_every=2, keep_every=4, boundaries=()
    )
    steps = _checkpoint_steps(directory, kept_every_4, 9)
    self.assertEqual(steps, [4, 6, 8])
    self.assertEmpty(kept_every_4.unkept(steps))
    # A run resumed with a schedule keeping the two latest only.
    latest_only = checkpointing.CheckpointSchedule(
        save_every=2, keep_every=None, boundaries=()
    )
    self.assertEqual(latest_only.unkept(steps), [4])
    steps = _checkpoint_steps(directory, latest_only, 10, start=9)
    self.assertEqual(steps, [8, 10])


if __name__ == '__main__':
  absltest.main()
