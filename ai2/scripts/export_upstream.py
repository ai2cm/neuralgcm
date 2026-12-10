#!/usr/bin/env python3
"""Generate a branch for an upstream (neuralgcm/neuralgcm) PR from a fork branch.

Each non-merge commit on FEATURE that is not on BASE (default: main) is replayed,
one by one, onto upstream's main. Changes to paths listed in
.github/fork-only-paths are left out, so those paths keep upstream's version.
Author name, email, date and message are kept; each replayed commit gets an
`Exported-From: <sha>` trailer. Commits that only touched fork-only paths, or
whose changes are already upstream, are skipped.

The result is written to the branch export/<name> (default name: FEATURE's
branch name). You can then add commits to that branch by hand, e.g. to propose
a change to a fork-only file such as README.md. Running the script again
rebuilds the branch on the latest upstream main and replays those hand-made
commits (the ones without an Exported-From trailer) on top, unfiltered.

Only stdlib is used, so this runs with any python3 >= 3.9:

    python3 ai2/scripts/export_upstream.py my-feature            # build export/my-feature
    python3 ai2/scripts/export_upstream.py my-feature --push     # ...and push it to origin
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence

UPSTREAM_URL = 'https://github.com/neuralgcm/neuralgcm.git'
UPSTREAM_REPO = 'neuralgcm/neuralgcm'
FORK_ONLY_FILE = '.github/fork-only-paths'
TRAILER = 'Exported-From'
BRANCH_PREFIX = 'export/'


class ExportError(Exception):
  pass


def git(
    *args: str,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    input: str | None = None,
    check: bool = True,
) -> str:
  full_env = None if env is None else {**os.environ, **env}
  proc = subprocess.run(
      ['git', *args],
      cwd=cwd,
      env=full_env,
      input=input,
      capture_output=True,
      text=True,
  )
  if check and proc.returncode != 0:
    raise ExportError(
        f'git {" ".join(args)} failed ({proc.returncode}):\n'
        f'{proc.stdout}{proc.stderr}'
    )
  return proc.stdout


def ref_exists(ref: str, cwd: str | None = None) -> bool:
  return (
      subprocess.run(
          ['git', 'rev-parse', '--verify', '--quiet', f'{ref}^{{commit}}'],
          cwd=cwd,
          capture_output=True,
      ).returncode
      == 0
  )


def parse_fork_only_paths(text: str) -> list[str]:
  paths = []
  for line in text.splitlines():
    line = line.strip()
    if line and not line.startswith('#'):
      paths.append(line)
  return paths


def exclude_pathspecs(paths: Sequence[str]) -> list[str]:
  return ['.'] + [f':(exclude){p}' for p in paths]


def trailer_value(
    commit: str, key: str = TRAILER, cwd: str | None = None
) -> str:
  return git(
      'log',
      '-1',
      f'--format=%(trailers:key={key},valueonly,separator=%x2C)',
      commit,
      cwd=cwd,
  ).strip()


def commits_to_export(base: str, feature: str) -> list[str]:
  out = git('rev-list', '--reverse', '--no-merges', f'{base}..{feature}')
  return out.split()


def manual_commits(upstream: str, branch: str) -> list[str]:
  """Commits on an existing export branch that were added by hand."""
  out = git('rev-list', '--reverse', '--no-merges', f'{upstream}..{branch}')
  return [c for c in out.split() if not trailer_value(c)]


def author_env(commit: str) -> dict[str, str]:
  name, email, date = (
      git('log', '-1', '--format=%an%x00%ae%x00%aD', commit)
      .rstrip('\n')
      .split('\x00')
  )
  return {
      'GIT_AUTHOR_NAME': name,
      'GIT_AUTHOR_EMAIL': email,
      'GIT_AUTHOR_DATE': date,
  }


def message_with_trailer(commit: str) -> str:
  message = git('log', '-1', '--format=%B', commit)
  return git(
      'interpret-trailers',
      '--if-exists',
      'replace',
      '--trailer',
      f'{TRAILER}: {commit}',
      input=message,
  )


@contextlib.contextmanager
def temporary_worktree(start: str) -> Iterator[str]:
  with tempfile.TemporaryDirectory(prefix='export-upstream-') as tmp:
    path = os.path.join(tmp, 'wt')
    git('worktree', 'add', '--detach', path, start)
    try:
      yield path
    finally:
      git('worktree', 'remove', '--force', path, check=False)


def replay_filtered(commit: str, pathspecs: Sequence[str], wt: str) -> str:
  """Applies commit's changes outside fork-only paths. Returns a status."""
  patch = git(
      'diff-tree',
      '-p',
      '--binary',
      '--full-index',
      '--no-renames',
      f'{commit}^',
      commit,
      '--',
      *pathspecs,
  )
  if not patch.strip():
    return 'skipped (only fork-only paths)'
  proc = subprocess.run(
      ['git', 'apply', '--3way', '--index', '--whitespace=nowarn'],
      cwd=wt,
      input=patch,
      capture_output=True,
      text=True,
  )
  if proc.returncode != 0:
    raise ExportError(
        f'Commit {commit[:12]} does not apply to upstream main:\n'
        f'{proc.stdout}{proc.stderr}\n'
        'It probably depends on fork changes that are not upstream yet '
        '(export those first), or conflicts with recent upstream changes.'
    )
  if not git('diff', '--cached', '--name-only', cwd=wt).strip():
    return 'skipped (already upstream)'
  git(
      'commit',
      '--quiet',
      '--no-verify',
      '-F',
      '-',
      cwd=wt,
      env=author_env(commit),
      input=message_with_trailer(commit),
  )
  return 'exported'


def replay_unfiltered(commit: str, wt: str) -> None:
  proc = subprocess.run(
      ['git', 'cherry-pick', '--allow-empty', commit],
      cwd=wt,
      capture_output=True,
      text=True,
  )
  if proc.returncode != 0:
    git('cherry-pick', '--abort', cwd=wt, check=False)
    raise ExportError(
        f'Hand-made commit {commit[:12]} no longer applies on the rebuilt '
        f'branch:\n{proc.stdout}{proc.stderr}'
    )


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('feature', help='Branch or commit to export.')
  parser.add_argument(
      '--base',
      default='main',
      help='Fork branch FEATURE was developed on (default: main).',
  )
  parser.add_argument(
      '--name',
      help=(
          'Export branch name, without the '
          f'{BRANCH_PREFIX!r} prefix (default: FEATURE).'
      ),
  )
  parser.add_argument(
      '--upstream-remote',
      default='upstream',
      help='Remote for neuralgcm/neuralgcm; added if missing.',
  )
  parser.add_argument('--upstream-branch', default='main')
  parser.add_argument(
      '--no-fetch',
      action='store_true',
      help='Use the already-fetched upstream branch.',
  )
  parser.add_argument(
      '--push',
      action='store_true',
      help='Force-push (with lease) the branch to origin.',
  )
  parser.add_argument(
      '--author-domain',
      default='allenai.org',
      help=(
          'Warn about commit authors outside this email domain, '
          "since Google's CLA check matches author emails. "
          "Pass '' to disable."
      ),
  )
  args = parser.parse_args(argv)

  try:
    return export(args)
  except ExportError as e:
    print(f'error: {e}', file=sys.stderr)
    return 1


def export(args: argparse.Namespace) -> int:
  remote = args.upstream_remote
  if remote not in git('remote').split():
    git('remote', 'add', remote, UPSTREAM_URL)
    print(f'Added remote {remote!r} -> {UPSTREAM_URL}')
  if not args.no_fetch:
    git('fetch', '--quiet', remote, args.upstream_branch)
  upstream = f'refs/remotes/{remote}/{args.upstream_branch}'
  if not ref_exists(upstream):
    raise ExportError(f'{upstream} not found; fetch it first.')

  feature = git('rev-parse', '--verify', f'{args.feature}^{{commit}}').strip()
  name = args.name or args.feature.removeprefix('refs/heads/')
  branch = BRANCH_PREFIX + name
  branch_ref = f'refs/heads/{branch}'

  fork_only = parse_fork_only_paths(
      git('show', f'{feature}:{FORK_ONLY_FILE}', check=False)
  )
  if not fork_only:
    raise ExportError(
        f'{FORK_ONLY_FILE} is missing or empty on {args.feature}.'
    )
  pathspecs = exclude_pathspecs(fork_only)

  commits = commits_to_export(args.base, feature)
  if not commits:
    raise ExportError(
        f'No commits on {args.feature} that are not on {args.base}.'
    )
  manual = (
      manual_commits(upstream, branch_ref) if ref_exists(branch_ref) else []
  )

  print(
      f'Exporting {len(commits)} commit(s) from {args.feature} onto '
      f'{remote}/{args.upstream_branch} as {branch}'
  )
  with temporary_worktree(upstream) as wt:
    for commit in commits:
      status = replay_filtered(commit, pathspecs, wt)
      subject = git('log', '-1', '--format=%h %an: %s', commit).strip()
      print(f'  {status:30} {subject}')
    for commit in manual:
      replay_unfiltered(commit, wt)
      subject = git('log', '-1', '--format=%h %an: %s', commit).strip()
      print(f'  {"kept (hand-made)":30} {subject}')
    head = git('rev-parse', 'HEAD', cwd=wt).strip()

  if head == git('rev-parse', upstream).strip():
    raise ExportError(
        'Nothing to export: every change is fork-only or already upstream.'
    )
  git('branch', '--force', branch, head)

  report(upstream, branch, fork_only, args.author_domain)

  if args.push:
    git('push', '--force-with-lease', 'origin', f'{branch}:{branch}')
    print(f'\nPushed {branch} to origin.')
  owner = github_owner()
  if owner:
    print(
        '\nOpen the upstream PR with:\n'
        f'  gh pr create --repo {UPSTREAM_REPO} --base {args.upstream_branch}'
        f' --head {owner}:{branch}'
    )
  return 0


def report(
    upstream: str, branch: str, fork_only: Sequence[str], author_domain: str
) -> None:
  changed = git('diff', '--name-status', upstream, branch).strip()
  print(f'\nFiles changed relative to upstream:\n{indent(changed)}')
  fork_only_changed = git(
      'diff', '--name-only', upstream, branch, '--', *fork_only
  ).strip()
  if fork_only_changed:
    print(
        '\nNote: fork-only paths changed by hand-made commits '
        f'(these WILL be in the upstream PR):\n{indent(fork_only_changed)}'
    )
  if author_domain:
    emails = set(git('log', '--format=%ae', f'{upstream}..{branch}').split())
    outside = sorted(e for e in emails if not e.endswith('@' + author_domain))
    if outside:
      print(
          f'\nWarning: authors outside @{author_domain} (check they are covered'
          f' by the contribution agreement):\n{indent(chr(10).join(outside))}'
      )


def github_owner() -> str | None:
  url = git('remote', 'get-url', 'origin', check=False).strip()
  for prefix in ('git@github.com:', 'https://github.com/'):
    if url.startswith(prefix):
      return url.removeprefix(prefix).split('/')[0]
  return None


def indent(text: str) -> str:
  return '\n'.join('  ' + line for line in text.splitlines())


if __name__ == '__main__':
  sys.exit(main())
