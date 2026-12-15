"""Tests of the schedules of checkpoints of training."""

import os

from absl.testing import absltest
from neuralgcm.plus import checkpointing
import numpy as np
import orbax.checkpoint as ocp


def _checkpoint_steps(
    directory: str, schedule: checkpointing.CheckpointSchedule, steps: int
) -> list[int]:
  """Returns the steps of the checkpoints left by a run of `steps` steps."""
  with schedule.manager(directory) as manager:
    for step in range(1, steps + 1):
      manager.save(step, args=ocp.args.StandardSave([np.zeros(1)]))
    manager.wait_until_finished()
  return sorted(int(name) for name in os.listdir(directory))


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

  def test_forced_save_is_off_schedule(self):
    schedule = checkpointing.CheckpointSchedule(save_every=2)
    directory = self.create_tempdir().full_path
    with schedule.manager(directory) as manager:
      args = ocp.args.StandardSave([np.zeros(1)])
      self.assertFalse(manager.save(3, args=args))
      self.assertTrue(manager.save(3, args=args, force=True))
      manager.wait_until_finished()
    self.assertEqual(os.listdir(directory), ['3'])


if __name__ == '__main__':
  absltest.main()
