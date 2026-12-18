"""Tests of the code version recorded with checkpoints."""

import os
import subprocess
from unittest import mock

from absl.testing import absltest
from neuralgcm.plus import provenance


def _git(directory: str, *args: str) -> str:
  env = os.environ | {
      'GIT_AUTHOR_NAME': 'Dev',
      'GIT_AUTHOR_EMAIL': 'dev@example.com',
      'GIT_COMMITTER_NAME': 'Dev',
      'GIT_COMMITTER_EMAIL': 'dev@example.com',
  }
  result = subprocess.run(
      ['git', *args],
      cwd=directory,
      env=env,
      capture_output=True,
      text=True,
      check=True,
  )
  return result.stdout.strip()


def _repository(directory: str) -> str:
  """Makes a repository of one commit in `directory`, returning its log."""
  _git(directory, 'init', '--quiet')
  with open(os.path.join(directory, 'code.py'), 'w') as f:
    f.write('x = 1\n')
  _git(directory, 'add', 'code.py')
  _git(directory, 'commit', '--quiet', '--message', 'first')
  return _git(directory, 'log', '--format=%H')


class CodeVersionTest(absltest.TestCase):

  def test_clean_repository(self):
    directory = self.create_tempdir().full_path
    log = _repository(directory)
    version = provenance.code_version(directory)
    # The log of a repository of one commit is that commit's hash.
    self.assertEqual(version.commit, log)
    self.assertLen(version.commit, 40)
    self.assertIs(version.dirty, False)

  def test_subdirectory_has_the_version_of_its_repository(self):
    directory = self.create_tempdir().full_path
    log = _repository(directory)
    subdirectory = os.path.join(directory, 'package')
    os.mkdir(subdirectory)
    version = provenance.code_version(subdirectory)
    self.assertEqual(version, provenance.CodeVersion(log, dirty=False))

  def test_modified_file_is_dirty(self):
    directory = self.create_tempdir().full_path
    log = _repository(directory)
    with open(os.path.join(directory, 'code.py'), 'w') as f:
      f.write('x = 2\n')
    version = provenance.code_version(directory)
    self.assertEqual(version, provenance.CodeVersion(log, dirty=True))

  def test_untracked_file_is_dirty(self):
    directory = self.create_tempdir().full_path
    _repository(directory)
    with open(os.path.join(directory, 'new.py'), 'w') as f:
      f.write('y = 1\n')
    self.assertIs(provenance.code_version(directory).dirty, True)

  def test_outside_a_repository_is_unknown(self):
    # GIT_CEILING_DIRECTORIES keeps git from finding a repository that the
    # temporary directory may itself be in.
    directory = self.create_tempdir().full_path
    parent = os.path.dirname(directory)
    with mock.patch.dict(os.environ, {'GIT_CEILING_DIRECTORIES': parent}):
      version = provenance.code_version(directory)
    self.assertEqual(version, provenance.CodeVersion(None, None))

  def test_metadata(self):
    self.assertEqual(
        provenance.CodeVersion('abc', True).metadata(),
        {'git_commit': 'abc', 'git_dirty': True},
    )

  def test_this_code_is_in_a_repository(self):
    # Tests run from a checkout, whose commit training would record.
    self.assertIsNotNone(provenance.this_code_version().commit)


if __name__ == '__main__':
  absltest.main()
