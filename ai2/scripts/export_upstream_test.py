"""Tests for export_upstream.py using throwaway git repositories."""

import os
import pathlib
import subprocess
import sys

import pytest

SCRIPT = pathlib.Path(__file__).with_name('export_upstream.py')


def git(cwd, *args, author=('Fork Dev', 'dev@allenai.org')):
  env = {
      **os.environ,
      'GIT_AUTHOR_NAME': author[0],
      'GIT_AUTHOR_EMAIL': author[1],
      'GIT_COMMITTER_NAME': 'Committer',
      'GIT_COMMITTER_EMAIL': 'committer@allenai.org',
      'GIT_CONFIG_GLOBAL': os.devnull,
      'GIT_CONFIG_NOSYSTEM': '1',
  }
  return subprocess.run(
      ['git', *args],
      cwd=cwd,
      env=env,
      check=True,
      capture_output=True,
      text=True,
  ).stdout


def write(repo, path, text):
  p = pathlib.Path(repo, path)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(text)


def commit(repo, files, message, author=('Fork Dev', 'dev@allenai.org')):
  for path, text in files.items():
    write(repo, path, text)
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', message, author=author)
  return git(repo, 'rev-parse', 'HEAD').strip()


def run_export(repo, *args):
  env = {
      **os.environ,
      'GIT_COMMITTER_NAME': 'Committer',
      'GIT_COMMITTER_EMAIL': 'committer@allenai.org',
      'GIT_CONFIG_GLOBAL': os.devnull,
      'GIT_CONFIG_NOSYSTEM': '1',
  }
  return subprocess.run(
      [sys.executable, str(SCRIPT), *args],
      cwd=repo,
      env=env,
      capture_output=True,
      text=True,
  )


def log(repo, rev_range, fmt):
  return git(repo, 'log', '--reverse', f'--format={fmt}', rev_range).split(
      '\n'
  )[:-1]


ALICE = ('Alice', 'alice@allenai.org')
BOB = ('Bob', 'bob@allenai.org')


@pytest.fixture
def repos(tmp_path):
  upstream = tmp_path / 'upstream'
  fork = tmp_path / 'fork'
  upstream.mkdir()
  git(upstream, 'init', '-q', '-b', 'main')
  commit(
      upstream,
      {'README.md': 'upstream readme\n', 'code.py': 'x = 1\n'},
      'initial',
      author=('Googler', 'g@google.com'),
  )
  git(tmp_path, 'clone', '-q', str(upstream), str(fork))
  git(fork, 'remote', 'add', 'upstream', str(upstream))
  git(fork, 'fetch', '-q', 'upstream')
  commit(
      fork,
      {
          '.github/fork-only-paths': (
              '# comment\n\n.github/fork-only-paths\nai2/\nREADME.md\n'
          ),
          'README.md': 'fork readme\n',
          'ai2/tool.py': 'tool\n',
      },
      'fork setup',
  )
  git(fork, 'checkout', '-q', '-b', 'feature')
  return upstream, fork


def test_exports_each_commit_with_authors_and_filters_fork_only(repos):
  upstream, fork = repos
  a = commit(
      fork,
      {
          'code.py': 'x = 2\n',
          'README.md': 'fork readme 2\n',
          'ai2/tool.py': 'tool 2\n',
      },
      'change x',
      author=ALICE,
  )
  b = commit(fork, {'new.py': 'y = 1\n'}, 'add new', author=BOB)
  commit(fork, {'ai2/tool.py': 'tool 3\n'}, 'fork only')

  result = run_export(fork, 'feature')
  assert result.returncode == 0, result.stderr

  rng = 'upstream/main..export/feature'
  assert log(fork, rng, '%an|%s') == ['Alice|change x', 'Bob|add new']
  assert log(
      fork, rng, '%(trailers:key=Exported-From,valueonly,separator=)'
  ) == [a, b]
  assert git(fork, 'show', 'export/feature:README.md') == 'upstream readme\n'
  assert git(fork, 'show', 'export/feature:code.py') == 'x = 2\n'
  assert git(fork, 'show', 'export/feature:new.py') == 'y = 1\n'
  files = git(fork, 'ls-tree', '-r', '--name-only', 'export/feature').split()
  assert not [f for f in files if f.startswith(('ai2/', '.github/'))]
  assert 'skipped (only fork-only paths)' in result.stdout


def test_reexport_rebases_on_upstream_and_keeps_hand_made_commits(repos):
  upstream, fork = repos
  commit(fork, {'code.py': 'x = 2\n'}, 'change x', author=ALICE)
  assert run_export(fork, 'feature').returncode == 0

  # Hand-made commit on the export branch proposing a README change upstream.
  git(fork, 'checkout', '-q', 'export/feature')
  commit(
      fork, {'README.md': 'proposed upstream readme\n'}, 'readme', author=BOB
  )
  git(fork, 'checkout', '-q', 'feature')

  # Upstream moves on, and the feature gets another commit.
  commit(
      upstream,
      {'other.py': 'z = 1\n'},
      'upstream change',
      author=('Googler', 'g@google.com'),
  )
  commit(fork, {'code.py': 'x = 3\n'}, 'change x again', author=ALICE)

  result = run_export(fork, 'feature')
  assert result.returncode == 0, result.stderr
  assert 'kept (hand-made)' in result.stdout
  assert 'README.md' in result.stdout  # reported as a fork-only path change

  assert log(fork, 'upstream/main..export/feature', '%an|%s') == [
      'Alice|change x',
      'Alice|change x again',
      'Bob|readme',
  ]
  assert (
      git(fork, 'merge-base', 'upstream/main', 'export/feature').strip()
      == git(fork, 'rev-parse', 'upstream/main').strip()
  )
  assert (
      git(fork, 'show', 'export/feature:README.md')
      == 'proposed upstream readme\n'
  )
  assert git(fork, 'show', 'export/feature:code.py') == 'x = 3\n'
  assert git(fork, 'show', 'export/feature:other.py') == 'z = 1\n'


def test_skips_changes_already_upstream(repos):
  upstream, fork = repos
  commit(fork, {'code.py': 'x = 2\n'}, 'change x', author=ALICE)
  commit(fork, {'new.py': 'y = 1\n'}, 'add new', author=BOB)
  # Copybara round trip: same change lands upstream as a different commit.
  commit(
      upstream,
      {'code.py': 'x = 2\n'},
      'change x (imported)',
      author=('Googler', 'g@google.com'),
  )

  result = run_export(fork, 'feature')
  assert result.returncode == 0, result.stderr
  assert 'skipped (already upstream)' in result.stdout
  assert log(fork, 'upstream/main..export/feature', '%an|%s') == ['Bob|add new']


def test_conflict_fails_without_touching_branch(repos):
  upstream, fork = repos
  commit(fork, {'code.py': 'x = 2\n'}, 'change x', author=ALICE)
  commit(
      upstream,
      {'code.py': 'x = 99\n'},
      'conflicting',
      author=('Googler', 'g@google.com'),
  )

  result = run_export(fork, 'feature')
  assert result.returncode == 1
  assert 'does not apply to upstream main' in result.stderr
  assert (
      subprocess.run(
          ['git', 'rev-parse', '--verify', '--quiet', 'export/feature'],
          cwd=fork,
          capture_output=True,
      ).returncode
      != 0
  )
  assert 'export-upstream-' not in git(fork, 'worktree', 'list')


def test_nothing_to_export(repos):
  _, fork = repos
  commit(fork, {'ai2/tool.py': 'tool 2\n'}, 'fork only')
  result = run_export(fork, 'feature')
  assert result.returncode == 1
  assert 'Nothing to export' in result.stderr


def test_warns_about_authors_outside_domain(repos):
  _, fork = repos
  commit(
      fork,
      {'code.py': 'x = 2\n'},
      'change x',
      author=('Personal', 'me@gmail.com'),
  )
  result = run_export(fork, 'feature')
  assert result.returncode == 0, result.stderr
  assert 'me@gmail.com' in result.stdout
