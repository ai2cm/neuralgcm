"""Tests for typecheck.sh using a throwaway git repository and a stub pyrefly."""

import os
import pathlib
import subprocess

SCRIPT = pathlib.Path(__file__).with_name('typecheck.sh').resolve()

ENV = {
    **os.environ,
    'GIT_AUTHOR_NAME': 'Dev',
    'GIT_AUTHOR_EMAIL': 'dev@allenai.org',
    'GIT_COMMITTER_NAME': 'Dev',
    'GIT_COMMITTER_EMAIL': 'dev@allenai.org',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
}

# Writes an empty baseline when asked to, and otherwise reports no errors.
# Appends the files in its working directory to $PYREFLY_LOG, if set.
STUB_PYREFLY = """#!/usr/bin/env bash
[[ -n ${PYREFLY_LOG:-} ]] && { ls; echo; } >> "$PYREFLY_LOG"
while [[ $# -gt 0 ]]; do
  case $1 in
    --baseline) baseline=$2; shift ;;
    --update-baseline) update=1 ;;
  esac
  shift
done
[[ -n ${update:-} ]] && echo '[]' > "$baseline"
exit 0
"""


def git(repo, *args):
  return subprocess.run(
      ['git', *args],
      cwd=repo,
      env=ENV,
      check=True,
      capture_output=True,
      text=True,
  ).stdout


def write_executable(path, text):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  path.chmod(0o755)


def test_pre_commit_hook_commits_the_staged_changes(tmp_path):
  repo = tmp_path / 'repo'
  repo.mkdir()
  git(repo, 'init', '-q')
  (repo / 'pyproject.toml').write_text('')
  (repo / 'a.py').write_text('x = 1\n')
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', 'base')
  write_executable(repo / '.venv/bin/python', '#!/bin/sh\n')
  stub = tmp_path / 'pyrefly'
  write_executable(stub, STUB_PYREFLY)
  hooks = tmp_path / 'hooks'
  write_executable(
      hooks / 'pre-commit',
      f'#!/bin/sh\nPYREFLY={stub} exec {SCRIPT} HEAD\n',
  )
  git(repo, 'config', 'core.hooksPath', str(hooks))
  (repo / '.git/info/exclude').write_text('.venv\n')

  (repo / 'b.py').write_text('y = 2\n')
  git(repo, 'add', 'b.py')
  git(repo, 'commit', '-q', '-m', 'add b')

  assert git(repo, 'ls-tree', '--name-only', 'HEAD').split() == [
      'a.py',
      'b.py',
      'pyproject.toml',
  ]
  assert git(repo, 'status', '--porcelain') == ''


def test_baseline_ignores_a_pyrefly_toml_at_the_base(tmp_path):
  # pyrefly prefers a pyrefly.toml to the settings in pyproject.toml, so one
  # left at the base would give the baseline different settings from HEAD's.
  repo = tmp_path / 'repo'
  repo.mkdir()
  git(repo, 'init', '-q')
  (repo / 'pyproject.toml').write_text('')
  (repo / 'pyrefly.toml').write_text('')
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', 'base')
  git(repo, 'rm', '-q', 'pyrefly.toml')
  git(repo, 'commit', '-q', '-m', 'drop pyrefly.toml')
  write_executable(repo / '.venv/bin/python', '#!/bin/sh\n')
  stub = tmp_path / 'pyrefly'
  write_executable(stub, STUB_PYREFLY)
  log = tmp_path / 'log'

  subprocess.run(
      [SCRIPT, 'HEAD~1'],
      cwd=repo,
      env={**ENV, 'PYREFLY': str(stub), 'PYREFLY_LOG': str(log)},
      check=True,
      capture_output=True,
  )

  base_files, head_files = log.read_text().split('\n\n')[:2]
  assert base_files.split() == ['pyproject.toml']
  assert head_files.split() == ['pyproject.toml']
