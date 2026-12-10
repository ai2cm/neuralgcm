"""The wandb conventions of our training runs that scoring relies on."""

import os
import shutil
import tempfile
from unittest import mock

from absl.testing import absltest
from ai2_neuralgcm import tracking

REMOTE = 'gs://bucket/run'


def _temporary_directory(test: absltest.TestCase) -> str:
  """A directory removed when `test` ends."""
  directory = tempfile.TemporaryDirectory()
  test.addCleanup(directory.cleanup)
  return directory.name


class WandbDirectoryTest(absltest.TestCase):

  def test_keeps_a_remote_runs_files_in_wandb_dir_or_a_temporary_one(self):
    local = _temporary_directory(self)
    self.assertEqual(tracking.wandb_directory(local), local)
    with mock.patch.dict(os.environ, {'WANDB_DIR': local}):
      self.assertEqual(tracking.wandb_directory(REMOTE), local)
    with mock.patch.dict(os.environ, {'WANDB_MODE': 'online'}):
      os.environ.pop('WANDB_DIR', None)
      with self.assertNoLogs(level='WARNING'):
        online = tracking.wandb_directory(REMOTE)
    # an offline run's only copy, warned of
    with mock.patch.dict(os.environ, {'WANDB_MODE': 'offline'}):
      os.environ.pop('WANDB_DIR', None)
      with self.assertLogs(level='WARNING') as logs:
        offline = tracking.wandb_directory(REMOTE)
    self.assertIn(offline, logs.output[0])
    for temporary in (online, offline):
      self.addCleanup(shutil.rmtree, temporary)
      self.assertTrue(os.path.isdir(temporary))


if __name__ == '__main__':
  absltest.main()
