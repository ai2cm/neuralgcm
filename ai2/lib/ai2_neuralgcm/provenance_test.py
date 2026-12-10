"""The source's git state, and what keeps a run's record from rebuilding it."""

import pathlib
import subprocess
import tempfile
from unittest import mock

from absl.testing import absltest
from ai2_neuralgcm import provenance

# who commits to the tests' scratch repositories
COMMITTER = ('-c', 'user.name=test', '-c', 'user.email=test@example.com')


def _git(directory: pathlib.Path, *arguments: str) -> str:
  return subprocess.run(
      ['git', '-C', str(directory), *arguments],
      check=True,
      capture_output=True,
      text=True,
  ).stdout.strip()


def _state(commit: str, dirty: bool, pushed: bool) -> dict[str, object]:
  return {'commit': commit, 'dirty': dirty, 'pushed': pushed}


class SourceStateTest(absltest.TestCase):

  def test_tells_apart_pushes_and_uncommitted_changes(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    root = pathlib.Path(temporary.name)
    remote, directory = root / 'remote.git', root / 'checkout'
    _git(root, 'init', '--quiet', '--bare', str(remote))
    _git(root, 'clone', '--quiet', str(remote), str(directory))
    tracked = directory / 'tracked.txt'
    tracked.write_text('first\n')
    _git(directory, 'add', 'tracked.txt')
    _git(directory, *COMMITTER, 'commit', '--quiet', '--message=first')
    committed = provenance.source_state(directory)
    self.assertEqual(committed['commit'], _git(directory, 'rev-parse', 'HEAD'))
    self.assertFalse(committed['dirty'])
    self.assertFalse(committed['pushed'])

    _git(directory, 'push', '--quiet', 'origin', 'HEAD')
    self.assertTrue(provenance.source_state(directory)['pushed'])

    tracked.write_text('second\n')
    edited = provenance.source_state(directory)
    self.assertTrue(edited['dirty'])
    self.assertNotEqual(
        edited['uncommitted_sha256'], committed['uncommitted_sha256']
    )

    # a new file, untracked as a patch's are, and then a change to it
    tracked.write_text('first\n')
    added = directory / 'added.txt'
    added.write_text('new\n')
    with_added = provenance.source_state(directory)
    self.assertTrue(with_added['dirty'])
    self.assertNotEqual(
        with_added['uncommitted_sha256'], committed['uncommitted_sha256']
    )
    added.write_text('changed\n')
    self.assertNotEqual(
        provenance.source_state(directory)['uncommitted_sha256'],
        with_added['uncommitted_sha256'],
    )

  def test_refuses_a_directory_outside_git(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    with self.assertRaisesRegex(RuntimeError, 'git state'):
      provenance.source_state(temporary.name)


class SourceProblemsTest(absltest.TestCase):

  def test_names_each_change_the_record_would_not_rebuild(self):
    # a submodule's own state is recorded, not checked: the checkout's covers it
    clean = {
        provenance.REPOSITORY: _state('b' * 40, dirty=False, pushed=True),
        'terrax': _state('c' * 40, dirty=True, pushed=False),
    }
    self.assertEqual(provenance.source_problems(clean), [])
    problems = provenance.source_problems(
        {provenance.REPOSITORY: _state('b' * 40, dirty=True, pushed=False)}
    )
    self.assertLen(problems, 2)
    self.assertIn('uncommitted', problems[0])
    self.assertIn('push it', problems[1])

  def test_refuses_an_unreproducible_run_unless_allowed(self):
    states = {provenance.REPOSITORY: _state('b' * 40, dirty=True, pushed=True)}
    with mock.patch.object(provenance, 'source_states', return_value=states):
      with self.assertRaisesRegex(RuntimeError, 'allow-unreproducible'):
        provenance.source_record(allow_unreproducible=False)
      recorded, problems = provenance.source_record(allow_unreproducible=True)
    self.assertEqual(recorded, states)
    self.assertLen(problems, 1)


class SourceStatesTest(absltest.TestCase):

  def test_records_this_checkout_and_each_submodule(self):
    states = provenance.source_states()
    self.assertEqual(
        set(states), {provenance.REPOSITORY, *provenance.SUBMODULES}
    )
    root = pathlib.Path(__file__).resolve().parents[3]
    for name in provenance.SUBMODULES:
      self.assertEqual(
          states[name]['commit'],
          _git(root / 'external' / name, 'rev-parse', 'HEAD'),
      )


if __name__ == '__main__':
  absltest.main()
