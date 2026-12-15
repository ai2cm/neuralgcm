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
STUB_PYREFLY = """#!/usr/bin/env bash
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
  (repo / 'pyrefly.toml').write_text('')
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
      'pyrefly.toml',
  ]
  assert git(repo, 'status', '--porcelain') == ''
