"""Tests for upstream_sync.py using throwaway git repositories."""

import os
import pathlib
import subprocess
import sys

import pytest

SCRIPT = pathlib.Path(__file__).with_name('upstream_sync.py')
ENV = {
    **os.environ,
    'GIT_AUTHOR_NAME': 'Dev',
    'GIT_AUTHOR_EMAIL': 'dev@allenai.org',
    'GIT_COMMITTER_NAME': 'Dev',
    'GIT_COMMITTER_EMAIL': 'dev@allenai.org',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
    # Local file:// submodules are disabled by default since git 2.38.1.
    'GIT_CONFIG_COUNT': '1',
    'GIT_CONFIG_KEY_0': 'protocol.file.allow',
    'GIT_CONFIG_VALUE_0': 'always',
}


def git(cwd, *args):
  return subprocess.run(['git', *args], cwd=cwd, env=ENV, check=True,
                        capture_output=True, text=True).stdout


def commit(repo, files, message):
  for path, text in files.items():
    p = pathlib.Path(repo, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', message)
  return git(repo, 'rev-parse', 'HEAD').strip()


def init(path, files):
  path.mkdir()
  git(path, 'init', '-q', '-b', 'main')
  commit(path, files, 'initial\n\nPiperOrigin-RevId: 100')


@pytest.fixture
def setup(tmp_path):
  """Upstream neuralgcm + dep, ai2cm forks of both, and a fork-of-main clone."""
  up, up_dep = tmp_path / 'up', tmp_path / 'up_dep'
  init(up, {'code.py': 'x = 1\n', 'README.md': 'upstream\n'})
  init(up_dep, {'dep.py': 'd = 1\n'})
  fork, fork_dep = tmp_path / 'fork', tmp_path / 'fork_dep'
  git(tmp_path, 'clone', '-q', '--bare', str(up), str(fork))
  git(tmp_path, 'clone', '-q', '--bare', str(up_dep), str(fork_dep))
  work = tmp_path / 'work'
  git(tmp_path, 'clone', '-q', str(fork), str(work))
  git(work, 'submodule', 'add', '-q', str(fork_dep), 'external/dep')
  commit(work, {'README.md': 'fork readme\n'}, 'fork setup')
  git(work, 'push', '-q', 'origin', 'main')
  return dict(up=up, up_dep=up_dep, fork=fork, fork_dep=fork_dep, work=work)


def run_sync(s, *args):
  return subprocess.run(
      [sys.executable, str(SCRIPT), '--no-lock',
       '--upstream-url', str(s['up']),
       '--submodule', f'external/dep={s["up_dep"]}',
       '--summary-file', str(s['work'] / '..' / 'summary.md'), *args],
      cwd=s['work'], env=ENV, capture_output=True, text=True)


def push_to_fork_main(s, dep_sha):
  git(s['up_dep'], 'push', '-q', str(s['fork_dep']), f'{dep_sha}:refs/heads/main')


def test_no_changes(setup):
  result = run_sync(setup)
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip().endswith('changed=false')


def test_merges_upstream_and_bumps_submodule(setup):
  s = setup
  commit(s['up'], {'code.py': 'x = 2\n'}, 'upstream change\n\nPiperOrigin-RevId: 200')
  dep_sha = commit(s['up_dep'], {'dep.py': 'd = 2\n'}, 'dep change\n\nPiperOrigin-RevId: 150')
  push_to_fork_main(s, dep_sha)

  result = run_sync(s)
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip().endswith('changed=true')
  w = s['work']
  assert git(w, 'show', 'HEAD:code.py') == 'x = 2\n'
  assert git(w, 'show', 'HEAD:README.md') == 'fork readme\n'
  assert git(w, 'rev-parse', 'HEAD:external/dep').strip() == dep_sha
  summary = (w / '..' / 'summary.md').read_text()
  assert 'upstream change (200)' in summary
  assert 'dep change (150)' in summary


def test_submodule_not_on_fork_fails(setup):
  s = setup
  commit(s['up_dep'], {'dep.py': 'd = 2\n'}, 'dep change')
  result = run_sync(s)
  assert result.returncode == 1
  assert "not on the fork's main yet" in result.stderr


def test_conflict_aborts_and_reports(setup):
  s = setup
  commit(s['up'], {'README.md': 'new upstream readme\n'}, 'upstream readme')
  result = run_sync(s)
  assert result.returncode == 2
  assert 'README.md' in (s['work'] / '..' / 'summary.md').read_text()
  assert not (s['work'] / '.git' / 'MERGE_HEAD').exists()


def test_reuse_branch_keeps_existing_commits(setup):
  s = setup
  w = s['work']
  commit(s['up'], {'code.py': 'x = 2\n'}, 'first upstream change')
  assert run_sync(s).returncode == 0
  # A person adds a fix to the open PR's branch, then pushes it.
  commit(w, {'fix.py': 'fix\n'}, 'manual fix')
  git(w, 'push', '-q', 'origin', 'automation/upstream-sync')
  commit(s['up'], {'other.py': 'y = 1\n'}, 'second upstream change')

  result = run_sync(s, '--reuse-branch')
  assert result.returncode == 0, result.stderr
  log = git(w, 'log', '--format=%s', 'HEAD')
  assert 'manual fix' in log
  assert git(w, 'show', 'HEAD:other.py') == 'y = 1\n'
  assert git(w, 'show', 'HEAD:fix.py') == 'fix\n'
  # The description covers everything relative to main, not just this run.
  summary = (w / '..' / 'summary.md').read_text()
  assert 'first upstream change' in summary
  assert 'second upstream change' in summary
