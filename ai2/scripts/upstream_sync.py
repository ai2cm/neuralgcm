#!/usr/bin/env python3
"""Merge upstream neuralgcm into a sync branch and bump the dependency submodules.

Used by the weekly ai2-upstream-sync workflow; it can also be run by hand.

The sync branch (default: automation/upstream-sync) is reused while its PR is
open: new upstream commits are merged on top, so commits people add to resolve
conflicts or fix tests are kept. When no PR is open, the branch is restarted
from our main.

Steps:
  1. Merge upstream main (neuralgcm/neuralgcm) into the branch.
  2. Move each submodule under external/ to the latest commit of its upstream
     main, which must already be on the ai2cm fork's main (sync the forks first).
  3. Re-lock ai2/uv.lock.
  4. Write a PR description summarizing what changed to --summary-file.

Exits 0 with "changed=true|false" printed on the last line. On a merge
conflict, exits 2 after aborting the merge and listing the conflicting files.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence

UPSTREAM_URL = 'https://github.com/neuralgcm/neuralgcm.git'
SUBMODULES = {
    'external/coordax': 'https://github.com/neuralgcm/coordax.git',
    'external/dinosaur': 'https://github.com/neuralgcm/dinosaur.git',
    'external/terrax': 'https://github.com/neuralgcm/terrax.git',
}
CONFLICT_EXIT = 2


class SyncError(Exception):
  pass


def run(*args: str, cwd: str | None = None, check: bool = True) -> str:
  proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
  if check and proc.returncode != 0:
    raise SyncError(f'{" ".join(args)} failed ({proc.returncode}):\n'
                    f'{proc.stdout}{proc.stderr}')
  return proc.stdout


def git(*args: str, cwd: str | None = None, check: bool = True) -> str:
  return run('git', *args, cwd=cwd, check=check)


def rev(ref: str, cwd: str | None = None) -> str:
  return git('rev-parse', '--verify', f'{ref}^{{commit}}', cwd=cwd).strip()


def ensure_remote(name: str, url: str, cwd: str | None = None) -> None:
  if name in git('remote', cwd=cwd).split():
    git('remote', 'set-url', name, url, cwd=cwd)
  else:
    git('remote', 'add', name, url, cwd=cwd)


def short_log(rev_range: str, cwd: str | None = None) -> list[str]:
  fmt = '%h %s (%(trailers:key=PiperOrigin-RevId,valueonly,separator=))'
  out = git('log', '--first-parent', '--format=' + fmt, rev_range, cwd=cwd)
  return [line.replace(' ()', '') for line in out.splitlines()]


def prepare_branch(branch: str, base: str, reuse: bool) -> None:
  if reuse:
    git('checkout', '-q', '-B', branch, f'origin/{branch}')
  else:
    git('checkout', '-q', '-B', branch, base)
  git('submodule', 'update', '--init', '--quiet')


def merge_upstream(upstream_ref: str) -> list[str]:
  """Merges upstream_ref; returns conflicting paths (merge aborted) or []."""
  proc = subprocess.run(
      ['git', 'merge', '--no-ff', '--no-edit', '-m',
       'Merge upstream neuralgcm/neuralgcm main', upstream_ref],
      capture_output=True, text=True,
  )
  if proc.returncode == 0:
    return []
  conflicts = git('diff', '--name-only', '--diff-filter=U').split()
  git('merge', '--abort', check=False)
  if not conflicts:
    raise SyncError(f'git merge failed:\n{proc.stdout}{proc.stderr}')
  return conflicts


def bump_submodule(path: str, upstream_url: str) -> list[str]:
  """Moves submodule to upstream main. Returns whether it moved."""
  ensure_remote('upstream', upstream_url, cwd=path)
  git('fetch', '--quiet', 'upstream', 'main', cwd=path)
  git('fetch', '--quiet', 'origin', 'main', cwd=path)
  old, new = rev('HEAD', cwd=path), rev('upstream/main', cwd=path)
  if old == new:
    return False
  if subprocess.run(['git', 'merge-base', '--is-ancestor', new, 'origin/main'],
                    cwd=path).returncode != 0:
    raise SyncError(
        f'{path}: upstream main {new[:12]} is not on the fork\'s main yet. '
        'Sync the fork (e.g. `gh repo sync ai2cm/<repo>`) and retry, so the '
        'pinned commit stays reachable from the fork.')
  git('checkout', '--quiet', new, cwd=path)
  git('add', path)
  return True


class MergeConflict(Exception):

  def __init__(self, paths: list[str]):
    super().__init__(paths)
    self.paths = paths


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--branch', default='automation/upstream-sync')
  parser.add_argument('--base', default='origin/main')
  parser.add_argument('--reuse-branch', action='store_true',
                      help='An open PR exists: continue from origin/BRANCH.')
  parser.add_argument('--summary-file', default='sync-summary.md')
  parser.add_argument('--no-lock', action='store_true',
                      help='Skip `uv lock` (for tests).')
  parser.add_argument('--upstream-url', default=UPSTREAM_URL)
  parser.add_argument('--submodule', action='append', metavar='PATH=URL',
                      help='Submodule path and its upstream URL (repeatable; '
                      'default: the external/ submodules).')
  args = parser.parse_args(argv)
  args.submodules = (
      dict(s.split('=', 1) for s in args.submodule) if args.submodule
      else SUBMODULES)
  try:
    changed = sync(args)
  except SyncError as e:
    print(f'error: {e}', file=sys.stderr)
    return 1
  except MergeConflict as e:
    print('Merge conflict with upstream in:\n  ' + '\n  '.join(e.paths),
          file=sys.stderr)
    with open(args.summary_file, 'w') as f:
      f.write('Merging upstream main conflicts in:\n\n'
              + ''.join(f'- `{p}`\n' for p in e.paths)
              + '\nResolve by merging `upstream/main` into this branch by '
              'hand and pushing; the next scheduled run continues from there.\n')
    return CONFLICT_EXIT
  print(f'changed={"true" if changed else "false"}')
  return 0


def sync(args: argparse.Namespace) -> bool:
  ensure_remote('upstream', args.upstream_url)
  git('fetch', '--quiet', 'upstream', 'main')
  git('fetch', '--quiet', 'origin')

  prepare_branch(args.branch, args.base, args.reuse_branch)
  start = rev('HEAD')

  if git('rev-list', '--count', 'HEAD..upstream/main').strip() != '0':
    conflicts = merge_upstream('upstream/main')
    if conflicts:
      raise MergeConflict(conflicts)

  bumped = [path.removeprefix('external/')
            for path, url in args.submodules.items()
            if bump_submodule(path, url)]
  if bumped:
    if not args.no_lock:
      run('uv', 'lock', '--project', 'ai2')
      git('add', 'ai2/uv.lock')
    git('commit', '--quiet', '-m',
        f'Bump {", ".join(bumped)} to upstream main')

  changed = rev('HEAD') != start
  write_summary(args.summary_file, summary_sections(args.base, args.submodules))
  return changed


def summary_sections(base: str, submodules: dict[str, str]
                     ) -> list[tuple[str, list[str]]]:
  """What the branch brings in relative to base, so the PR description stays
  complete however many runs contributed to it."""
  sections = [('neuralgcm', short_log(f'{base}..upstream/main'))]
  for path in submodules:
    old = git('rev-parse', f'{base}:{path}').strip()
    new = git('rev-parse', f'HEAD:{path}').strip()
    log = short_log(f'{old}..{new}', cwd=path) if old != new else []
    sections.append((path.removeprefix('external/'), log))
  return sections


def write_summary(path: str, sections: list[tuple[str, list[str]]]) -> None:
  lines = [
      'Automated weekly sync with upstream (see `ai2/scripts/upstream_sync.py`).',
      'This PR is updated in place each week while it is open.',
      '',
      'Merges [neuralgcm/neuralgcm](https://github.com/neuralgcm/neuralgcm) '
      'main and moves the `external/` submodules to their upstream main. '
      'The number after each commit is its `PiperOrigin-RevId`, which orders '
      'commits across repositories.',
      '',
      'If the deps-only image check fails, rebuild the image '
      '(`make build_deps_only_image`) and commit the result to this branch.',
  ]
  for name, log in sections:
    lines += ['', f'### {name}', '']
    lines += [f'- {entry}' for entry in log] if log else ['No new commits.']
  with open(path, 'w') as f:
    f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
  sys.exit(main())
