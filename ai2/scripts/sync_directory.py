#!/usr/bin/env python3
"""Keep directories that copy other repositories in step with them.

A synced directory, such as external/fesom_jax, holds a copy of another
repository's files. ai2/synced_directories.toml records, for each one, the
directory, the upstream repository, an Ai2 fork of that repository, and the
upstream commit the copy is based on. The copy is always that commit plus our
own changes, so our changes are the difference between the two.

We change the copy like any other code here, in PRs to this repository. Keep
those changes in commits of their own, with messages written for the upstream
project: `export` turns them into the commits of an upstream PR.

  sync NAME REV     Move the copy onto upstream commit REV (a commit, branch or
                    tag of the upstream repository). Our changes are reapplied
                    with a 3-way merge, and the recorded commit becomes REV;
                    the first sync of a new entry imports REV unchanged. The
                    result is staged, not committed. A conflict is left marked
                    in the files, as by `git merge`. Before the copy changes,
                    the fork's branch is fast-forwarded to REV, so the fork
                    keeps every commit a copy has been based on, whatever
                    happens upstream.
  export NAME ...   Build a branch for an upstream PR from changes to the copy:
                    those in fork PRs (--pr, which works after the PR has been
                    squash-merged and its branch deleted), on branches
                    (--branch) or in single commits (--commit). Each commit is
                    replayed onto upstream's branch with `git format-patch
                    --relative` and `git am`, keeping its author, date and
                    message; changes outside the copy are left out. The result
                    is the local branch export-NAME/<name>; with --push it is
                    also pushed to the fork as export/<name>, ready for a PR
                    to upstream.
  check [NAME]      Check that each recorded commit is on its fork's branch and
                    that no conflict markers are left in the copy (as staged),
                    and list the changes we carry relative to upstream.

Only the standard library is used; needs python3 >= 3.11 (for tomllib):

    python3 ai2/scripts/sync_directory.py sync fesom_jax d7e4e5d
    python3 ai2/scripts/sync_directory.py export fesom_jax --pr 25 --push
    python3 ai2/scripts/sync_directory.py check
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator, Sequence

CONFIG = 'ai2/synced_directories.toml'
KEYS = ('directory', 'upstream', 'fork', 'fork_push', 'branch', 'commit')
EXPORT_PREFIX = 'export/'
SHA = re.compile(r'[0-9a-f]{40}')
NAME = re.compile(r'[A-Za-z0-9_.-]+')
# A line git writes at the start or end of a conflict. "=======" alone is left
# out: it is a common underline in text files.
CONFLICT_MARKER = r'^(<<<<<<<|>>>>>>>)( |$)'


class SyncError(Exception):
  pass


def run_git(
    args: Sequence[str], cwd: str | None = None, input: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
  return subprocess.run(
      ['git', *args], cwd=cwd, input=input, capture_output=True
  )


def git_bytes(
    *args: str, cwd: str | None = None, input: bytes | None = None
) -> bytes:
  """Runs git, raising SyncError on failure. Returns stdout unchanged."""
  process = run_git(args, cwd=cwd, input=input)
  if process.returncode != 0:
    raise SyncError(
        f'git {" ".join(args)} failed ({process.returncode}):\n'
        + decode(process.stdout + process.stderr)
    )
  return process.stdout


def git(*args: str, cwd: str | None = None, check: bool = True) -> str:
  """Runs git and returns its stdout as text."""
  if check:
    return decode(git_bytes(*args, cwd=cwd))
  return decode(run_git(args, cwd=cwd).stdout)


def git_succeeds(*args: str) -> bool:
  return run_git(args).returncode == 0


def decode(output: bytes) -> str:
  return output.decode('utf-8', errors='replace')


def short(sha: str) -> str:
  return sha[:12]


def indent(text: str) -> str:
  return '\n'.join('  ' + line for line in text.splitlines())


@dataclasses.dataclass(frozen=True)
class SyncedDirectory:
  """One entry of ai2/synced_directories.toml."""

  name: str
  directory: str
  upstream: str
  fork: str
  fork_push: str
  branch: str
  commit: str

  def __post_init__(self):
    if not NAME.fullmatch(self.name):
      raise SyncError(
          f'{CONFIG}: [{self.name}] must be named with letters, digits, '
          "'_', '.' or '-' only."
      )
    path = pathlib.PurePosixPath(self.directory)
    if (
        not self.directory
        or path.is_absolute()
        or '..' in path.parts
        or str(path) in ('.', '')
        or str(path) != self.directory
    ):
      raise SyncError(
          f'{CONFIG}: [{self.name}] directory = {self.directory!r} must be a '
          'relative path inside the repository with no trailing slash, e.g. '
          f'"external/{self.name}".'
      )
    for key in ('upstream', 'fork', 'fork_push', 'branch'):
      if not getattr(self, key):
        raise SyncError(f'{CONFIG}: [{self.name}] {key} is empty.')
    if self.commit and not SHA.fullmatch(self.commit):
      raise SyncError(
          f'{CONFIG}: [{self.name}] commit = {self.commit!r} must be a full '
          '40-character commit hash, or "" before the first sync.'
      )

  @property
  def refs_prefix(self) -> str:
    return f'refs/synced-directories/{self.name}'

  @property
  def upstream_heads(self) -> str:
    return f'{self.refs_prefix}/upstream/heads'

  @property
  def upstream_tags(self) -> str:
    return f'{self.refs_prefix}/upstream/tags'

  @property
  def upstream_branch(self) -> str:
    """Where upstream's branch is fetched to."""
    return f'{self.upstream_heads}/{self.branch}'

  @property
  def fork_branch(self) -> str:
    """Where the fork's branch is fetched to."""
    return f'{self.refs_prefix}/fork/{self.branch}'


def load_config(path: str = CONFIG) -> dict[str, SyncedDirectory]:
  try:
    text = pathlib.Path(path).read_text()
  except FileNotFoundError:
    raise SyncError(f'{path} not found.') from None
  try:
    data = tomllib.loads(text)
  except tomllib.TOMLDecodeError as e:
    raise SyncError(f'{path}: {e}') from None
  lines = text.splitlines(keepends=True)
  entries = {}
  for name, table in data.items():
    if not isinstance(table, dict):
      raise SyncError(f'{path}: {name} must be a table, [{name}].')
    missing = [k for k in KEYS if k not in table]
    unknown = sorted(set(table) - set(KEYS))
    if missing or unknown:
      raise SyncError(
          f'{path}: [{name}] needs exactly the keys {", ".join(KEYS)}'
          + (f'; missing {", ".join(missing)}' if missing else '')
          + (f'; unknown {", ".join(unknown)}' if unknown else '')
          + '.'
      )
    not_strings = [k for k in KEYS if not isinstance(table[k], str)]
    if not_strings:
      raise SyncError(
          f'{path}: [{name}] {", ".join(not_strings)} must be strings.'
      )
    entries[name] = SyncedDirectory(name=name, **table)
    # Checked here so that sync, which rewrites this line last, fails before
    # it changes anything.
    commit_line(lines, name, path)
  return entries


def get_entry(
    entries: dict[str, SyncedDirectory], name: str
) -> SyncedDirectory:
  if name not in entries:
    known = ', '.join(sorted(entries)) or 'none'
    raise SyncError(f'No [{name}] in {CONFIG} (entries: {known}).')
  return entries[name]


def commit_line(lines: Sequence[str], name: str, path: str) -> int:
  """The index of table [name]'s `commit = "..."` line, the one sync rewrites.

  Raises SyncError unless there is exactly one, with a double-quoted value.
  """
  table = None
  matches = []
  for i, line in enumerate(lines):
    stripped = line.split('#', 1)[0].strip()
    if stripped.startswith('['):
      table = stripped
    elif table == f'[{name}]' and re.match(r'commit\s*=', stripped):
      matches.append(i)
  if len(matches) != 1 or not re.fullmatch(
      r'commit\s*=\s*"[^"]*"', lines[matches[0]].split('#', 1)[0].strip()
  ):
    raise SyncError(
        f'{path}: [{name}] needs one line `commit = "..."`, in double quotes,'
        f' which sync rewrites; found {len(matches)} commit line(s)'
        + (f': {lines[matches[0]].strip()}' if len(matches) == 1 else '.')
    )
  return matches[0]


def set_commit(name: str, sha: str, path: str = CONFIG) -> None:
  """Rewrites the `commit` line of table [name], keeping the file's comments."""
  lines = pathlib.Path(path).read_text().splitlines(keepends=True)
  i = commit_line(lines, name, path)
  lines[i] = re.sub(r'=\s*"[^"]*"', f'= "{sha}"', lines[i], count=1)
  pathlib.Path(path).write_text(''.join(lines))
  if load_config(path)[name].commit != sha:
    raise SyncError(f'{path}: could not record commit {sha} in [{name}].')


def fetch_upstream(entry: SyncedDirectory, everything: bool) -> None:
  """Fetches upstream's branch, or all its branches and tags."""
  if everything:
    git(
        'fetch',
        '--quiet',
        '--no-tags',
        '--prune',
        entry.upstream,
        f'+refs/heads/*:{entry.upstream_heads}/*',
        f'+refs/tags/*:{entry.upstream_tags}/*',
    )
  else:
    git(
        'fetch',
        '--quiet',
        '--no-tags',
        entry.upstream,
        f'+refs/heads/{entry.branch}:{entry.upstream_branch}',
    )


def fetch_fork(entry: SyncedDirectory) -> None:
  git(
      'fetch',
      '--quiet',
      '--no-tags',
      entry.fork,
      f'+refs/heads/{entry.branch}:{entry.fork_branch}',
  )


def commit_exists(rev: str) -> bool:
  return git_succeeds('rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}')


def is_ancestor(ancestor: str, descendant: str) -> bool:
  return git_succeeds('merge-base', '--is-ancestor', ancestor, descendant)


def resolve_upstream(entry: SyncedDirectory, rev: str) -> str:
  """Returns the commit REV names, refusing one that is not upstream's."""
  for ref in (
      f'{entry.upstream_heads}/{rev}',
      f'{entry.upstream_tags}/{rev}',
  ):
    if commit_exists(ref):
      return git('rev-parse', f'{ref}^{{commit}}').strip()
  if not (re.fullmatch(r'[0-9a-f]{7,40}', rev) and commit_exists(rev)):
    raise SyncError(
        f'{rev!r} is not a branch, tag or commit of {entry.upstream}.'
    )
  sha = git('rev-parse', f'{rev}^{{commit}}').strip()
  containing = git(
      'for-each-ref',
      '--contains',
      sha,
      '--format=%(refname)',
      entry.upstream_heads,
      entry.upstream_tags,
  )
  if not containing.strip():
    raise SyncError(
        f'{short(sha)} is not on any branch or tag of {entry.upstream}.'
    )
  return sha


def require_clean(entry: SyncedDirectory) -> None:
  status = git(
      'status',
      '--porcelain',
      '--untracked-files=all',
      '--',
      entry.directory,
      CONFIG,
  )
  if status.strip():
    raise SyncError(
        f'Commit or discard these changes before syncing:\n{indent(status)}'
    )


@contextlib.contextmanager
def temporary_worktree(start: str) -> Iterator[str]:
  with tempfile.TemporaryDirectory(prefix='sync-directory-') as tmp:
    path = os.path.join(tmp, 'worktree')
    git('worktree', 'add', '--quiet', '--detach', path, start)
    try:
      yield path
    finally:
      git('worktree', 'remove', '--force', path, check=False)


def tree_diff(old: str, new: str) -> bytes:
  return git_bytes('diff', '--binary', '--full-index', '--no-renames', old, new)


# sync


def sync(entry: SyncedDirectory, rev: str) -> int:
  require_clean(entry)
  fetch_upstream(entry, everything=True)
  new = resolve_upstream(entry, rev)
  fetch_fork(entry)
  if entry.commit and not commit_exists(entry.commit):
    raise SyncError(
        f'The recorded commit {short(entry.commit)} is on neither'
        f' {entry.upstream} nor {entry.fork}.'
    )
  if entry.commit == new:
    print(f'{entry.name} is already based on {short(new)}.')
    return 0
  if entry.commit:
    result, conflicts = merge_onto(entry, new)
  else:
    require_free_directory(entry)
    result, conflicts = None, []
  fast_forward_fork(entry, new)
  if result is None:
    git('read-tree', f'--prefix={entry.directory}/', '-u', f'{new}^{{tree}}')
  else:
    replace_copy(entry, result)
  set_commit(entry.name, new)
  git('add', CONFIG)
  report_sync(entry, new, conflicts)
  return 1 if conflicts else 0


def fast_forward_fork(entry: SyncedDirectory, new: str) -> None:
  """Moves the fork's branch to NEW, refusing anything but a fast-forward."""
  if is_ancestor(new, entry.fork_branch):
    return
  if not is_ancestor(entry.fork_branch, new):
    fork_head = git('rev-parse', entry.fork_branch).strip()
    raise SyncError(
        f'{entry.fork} {entry.branch} ({short(fork_head)}) is not an'
        f' ancestor of {short(new)}: the fork and upstream have diverged (did'
        " upstream rewrite its history?). Nothing was changed. Keep the fork's"
        ' commits on another branch of the fork before moving its'
        f' {entry.branch}, since earlier copies were based on them.'
    )
  git(
      'push',
      '--quiet',
      entry.fork_push,
      f'{new}:refs/heads/{entry.branch}',
  )
  fetch_fork(entry)
  print(f'Fast-forwarded {entry.fork} {entry.branch} to {short(new)}.')


def require_free_directory(entry: SyncedDirectory) -> None:
  """Refuses a first import over files whose upstream commit is unknown."""
  occupied = git_succeeds(
      'rev-parse', '--verify', '--quiet', f'HEAD:{entry.directory}'
  )
  occupied |= os.path.lexists(entry.directory) and not (
      os.path.isdir(entry.directory) and not os.listdir(entry.directory)
  )
  if occupied:
    raise SyncError(
        f'{entry.directory} already exists, but {CONFIG} records no commit'
        f' for [{entry.name}], so it is not known which upstream commit it'
        ' holds.'
    )


def current_copy(entry: SyncedDirectory) -> str:
  """The tree object of the copy at HEAD."""
  return git('rev-parse', '--verify', f'HEAD:{entry.directory}').strip()


def merge_onto(entry: SyncedDirectory, new: str) -> tuple[str, list[str]]:
  """Reapplies our changes to the copy onto NEW, without touching the copy.

  Returns the resulting tree object and the files left with conflicts in it.
  """
  ours = tree_diff(f'{entry.commit}^{{tree}}', current_copy(entry))
  conflicts = []
  with temporary_worktree(new) as worktree:
    if ours.strip():
      process = run_git(
          ['apply', '--3way', '--whitespace=nowarn'], cwd=worktree, input=ours
      )
      conflicts = git(
          'diff', '--name-only', '--diff-filter=U', cwd=worktree
      ).split()
      if process.returncode != 0 and not conflicts:
        raise SyncError(
            f'Our changes to {entry.directory} could not be reapplied onto'
            f' {short(new)}; nothing was changed:\n'
            f'{decode(process.stdout + process.stderr)}\n'
            'This happens when upstream deleted a file we changed, or changed'
            ' a file we deleted. Bring our side in line first, in a PR here:'
            ' drop our change to that file, or restore the file. Then sync'
            ' again.'
        )
      git('add', '--all', cwd=worktree)
    return git('write-tree', cwd=worktree).strip(), conflicts


def replace_copy(entry: SyncedDirectory, result: str) -> None:
  """Makes the copy, in the index and working tree, the tree RESULT."""
  change = tree_diff(current_copy(entry), result)
  if change.strip():
    git_bytes(
        'apply',
        '--index',
        f'--directory={entry.directory}',
        '--whitespace=nowarn',
        input=change,
    )


def staged_tree(entry: SyncedDirectory) -> str:
  return git('write-tree', f'--prefix={entry.directory}/').strip()


def carried_changes(entry: SyncedDirectory, commit: str) -> str:
  return git(
      'diff', '--stat=100', f'{commit}^{{tree}}', staged_tree(entry)
  ).rstrip()


def report_sync(
    entry: SyncedDirectory, new: str, conflicts: Sequence[str]
) -> None:
  old = short(entry.commit) if entry.commit else 'nothing'
  print(f'{entry.name}: {old} -> {short(new)} ({entry.upstream})')
  carried = carried_changes(entry, new)
  print(
      f'Changes we carry relative to {short(new)}:\n{indent(carried)}'
      if carried
      else f'{entry.directory} is exactly upstream at {short(new)}.'
  )
  if conflicts:
    paths = '\n'.join(f'{entry.directory}/{conflict}' for conflict in conflicts)
    print(
        f'\nConflicts, left marked in:\n{indent(paths)}\nIn each, the side'
        " after `<<<<<<< ours` is upstream's new text and the side before"
        ' `>>>>>>> theirs` is our change. Resolve them and `git add` the'
        ' files; `make check_directories` fails while markers remain.\nTo'
        ' abandon this sync instead:\n  git restore --source=HEAD --staged'
        f' --worktree -- {entry.directory} {CONFIG}'
    )
  changed = git(
      'diff',
      '--cached',
      '--name-only',
      '--',
      f'{entry.directory}/pyproject.toml',
  )
  if changed.strip():
    print(
        f'\n{entry.directory}/pyproject.toml changed: run `make lock` and'
        ' commit ai2/uv.lock with this sync.'
    )
  print(
      '\nThe result is staged: review it with `git diff --cached`, test it '
      'and commit it.'
  )


# export


class AppendSource(argparse.Action):
  """Collects --pr, --branch and --commit in the order they are given."""

  def __call__(self, parser, namespace, values, option_string=None):
    namespace.sources = [*namespace.sources, (self.dest, values)]


def export(
    entry: SyncedDirectory,
    sources: Sequence[tuple[str, str]],
    name: str | None,
    base: str | None,
    remote: str,
    push: bool,
) -> int:
  if not entry.commit:
    raise SyncError(
        f'[{entry.name}] has not been synced yet; nothing to export.'
    )
  name = name or default_export_name(sources)
  if base is None:
    git('fetch', '--quiet', '--no-tags', remote, 'main')
    base = f'refs/remotes/{remote}/main'
  commits = collect_commits(entry, sources, base, remote)
  fetch_upstream(entry, everything=False)
  onto = entry.upstream_branch

  with tempfile.TemporaryDirectory(prefix='sync-directory-patches-') as tmp:
    patches = []
    for i, commit in enumerate(commits, 1):
      patch = pathlib.Path(tmp, f'{i:04d}.patch')
      patch.write_bytes(
          git_bytes(
              'format-patch',
              '-1',
              '--stdout',
              '--keep-subject',
              f'--relative={entry.directory}',
              commit,
              '--',
              entry.directory,
          )
      )
      patches.append(str(patch))
    with temporary_worktree(onto) as worktree:
      process = run_git(
          ['am', '--3way', '--keep', '--quiet', *patches], cwd=worktree
      )
      if process.returncode != 0:
        git('am', '--abort', cwd=worktree, check=False)
        raise SyncError(
            'The commits do not apply to'
            f' {entry.upstream} {entry.branch}; nothing was written'
            f' or pushed:\n{decode(process.stdout + process.stderr)}\nUpstream'
            ' has probably changed the same lines, or a commit depends on one'
            ' that is not exported with it.'
        )
      head = git('rev-parse', 'HEAD', cwd=worktree).strip()

  local = f'export-{entry.name}/{name}'
  git('branch', '--force', local, head)
  report_export(entry, commits, onto, local)
  remote_branch = f'{EXPORT_PREFIX}{name}'
  if push:
    push_export(entry, head, remote_branch)
  print_pr_command(entry, remote_branch, pushed=push)
  return 0


def default_export_name(sources: Sequence[tuple[str, str]]) -> str:
  if len(sources) != 1:
    raise SyncError('Give --name for an export from several sources.')
  kind, value = sources[0]
  if kind == 'pr':
    return f'pr-{value}'
  if kind == 'branch':
    return value.removeprefix('refs/heads/')
  return short(git('rev-parse', f'{value}^{{commit}}').strip())


def collect_commits(
    entry: SyncedDirectory,
    sources: Sequence[tuple[str, str]],
    base: str,
    remote: str,
) -> list[str]:
  """The non-merge commits to export, oldest first within each source."""
  commits = []
  for kind, value in sources:
    if kind == 'pr':
      ref = f'refs/synced-directories/pull/{value}'
      git(
          'fetch',
          '--quiet',
          '--no-tags',
          remote,
          f'+refs/pull/{value}/head:{ref}',
      )
      found = commits_touching(entry, f'{base}..{ref}')
      label = f'PR #{value}'
    elif kind == 'branch':
      found = commits_touching(entry, f'{base}..{value}')
      label = f'branch {value}'
    else:
      sha = git('rev-parse', '--verify', f'{value}^{{commit}}').strip()
      if len(git('rev-list', '--parents', '-1', sha).split()) > 2:
        raise SyncError(f'{short(sha)} is a merge commit; export its parents.')
      found = [sha] if touches_directory(entry, sha) else []
      label = f'commit {short(sha)}'
    if not found:
      raise SyncError(
          f'{label} has no commits that change {entry.directory}/'
          + (f' (relative to {base}).' if kind != 'commit' else '.')
      )
    commits += [commit for commit in found if commit not in commits]
  return commits


def commits_touching(entry: SyncedDirectory, rev_range: str) -> list[str]:
  return git(
      'rev-list',
      '--reverse',
      '--no-merges',
      rev_range,
      '--',
      entry.directory,
  ).split()


def changed_paths(commit: str, *pathspecs: str) -> str:
  return git(
      'diff-tree',
      '--no-commit-id',
      '--name-only',
      '-r',
      '--root',
      commit,
      '--',
      *pathspecs,
  ).strip()


def touches_directory(entry: SyncedDirectory, commit: str) -> bool:
  return bool(changed_paths(commit, entry.directory))


def touches_outside(entry: SyncedDirectory, commit: str) -> bool:
  return bool(changed_paths(commit, '.', f':(exclude){entry.directory}'))


def report_export(
    entry: SyncedDirectory, commits: Sequence[str], onto: str, local: str
) -> None:
  exported = git('log', '--reverse', '--format=%h %an: %s', f'{onto}..{local}')
  base = short(git('rev-parse', onto).strip())
  print(
      f'Built {local}: {len(commits)} commit(s) from this repository, on '
      f'{entry.upstream} {entry.branch} ({base}):\n'
      f'{indent(exported)}'
  )
  dropped = len(commits) - len(exported.splitlines())
  if dropped:
    print(f'{dropped} commit(s) were already upstream and were left out.')
  mixed = [commit for commit in commits if touches_outside(entry, commit)]
  if mixed:
    subjects = '\n'.join(
        git('log', '-1', '--format=%h %s', commit).strip() for commit in mixed
    )
    print(
        f'\nThese commits also changed files outside {entry.directory}/.'
        ' Only their changes to it were exported, with their messages'
        ' unchanged; check that the messages suit'
        f' upstream:\n{indent(subjects)}'
    )
  stat = git('diff', '--stat=100', onto, local).rstrip()
  print(f'\nFiles changed relative to upstream:\n{indent(stat)}')


def push_export(entry: SyncedDirectory, head: str, remote_branch: str) -> None:
  """Pushes HEAD to the fork, replacing only what this checkout last pushed."""
  ref = f'refs/heads/{remote_branch}'
  pushed = f'{entry.refs_prefix}/pushed/{remote_branch}'
  on_fork = git('ls-remote', entry.fork_push, ref).strip()
  expected = (
      git('rev-parse', '--verify', '--quiet', pushed, check=False).strip()
      if on_fork
      else ''
  )
  process = run_git([
      'push',
      '--quiet',
      f'--force-with-lease={ref}:{expected}',
      entry.fork_push,
      f'{head}:{ref}',
  ])
  if process.returncode != 0:
    raise SyncError(
        f'Did not push: {remote_branch} on {entry.fork_push} is not what this'
        ' checkout last pushed there (it was pushed by hand, or from another'
        f' checkout). Look at it with `git fetch {entry.fork} {remote_branch}`'
        ' and `git log FETCH_HEAD`, make any change it holds here, then delete'
        ' the branch on the fork and export again.\n'
        + decode(process.stdout + process.stderr)
    )
  git('update-ref', pushed, head)
  print(f'\nPushed {remote_branch} to {entry.fork_push}.')


def github_repo(url: str) -> str | None:
  """'owner/name' for a GitHub URL, else None."""
  for prefix in ('git@github.com:', 'https://github.com/'):
    if url.startswith(prefix):
      return url.removeprefix(prefix).removesuffix('.git')
  return None


def print_pr_command(
    entry: SyncedDirectory, remote_branch: str, pushed: bool
) -> None:
  upstream, fork = github_repo(entry.upstream), github_repo(entry.fork_push)
  if not (upstream and fork):
    return
  action = 'Open' if pushed else 'Push it with --push, then open'
  print(
      f'\n{action} the upstream PR with:\n'
      f'  gh pr create --repo {upstream} --base {entry.branch} '
      f'--head {fork.split("/")[0]}:{remote_branch}'
  )


# check


def check(entries: Sequence[SyncedDirectory]) -> int:
  if not entries:
    print(f'No synced directories in {CONFIG}.')
    return 0
  failed = False
  for entry in entries:
    problems = check_entry(entry)
    if problems:
      failed = True
      print(f'{entry.name}: FAILED')
      for problem in problems:
        print(indent(f'- {problem}'))
  return 1 if failed else 0


def check_entry(entry: SyncedDirectory) -> list[str]:
  """Checks one entry, printing what it carries. Returns its problems."""
  if not entry.commit:
    return [
        f'no recorded commit: run `make sync_directory SYNC_NAME={entry.name} '
        'REV=<upstream commit>`.'
    ]
  if not git('ls-files', '--', entry.directory).strip():
    return [f'{entry.directory} is not in the repository.']
  problems = []
  fetch_fork(entry)
  if not (
      commit_exists(entry.commit)
      and is_ancestor(entry.commit, entry.fork_branch)
  ):
    problems.append(
        f'the recorded commit {short(entry.commit)} is not on'
        f' {entry.fork} {entry.branch}. `make sync_directory`'
        ' fast-forwards the fork; otherwise push the commit there.'
    )
  grep = run_git([
      'grep',
      '--cached',
      '-l',
      '-E',
      CONFLICT_MARKER,
      '--',
      entry.directory,
  ])
  if grep.returncode > 1:  # 1 means no match.
    raise SyncError(
        f'Searching {entry.directory} for conflict markers failed:\n'
        + decode(grep.stdout + grep.stderr)
    )
  markers = decode(grep.stdout)
  if markers.strip():
    problems.append(f'conflict markers left in:\n{indent(markers)}')
  if git('ls-files', '--unmerged', '--', entry.directory).strip():
    problems.append(
        f'{entry.directory} has unmerged files; resolve and add them.'
    )
  elif commit_exists(entry.commit):
    carried = carried_changes(entry, entry.commit)
    print(
        f'{entry.name}: {entry.directory}/ = {entry.upstream} at'
        f' {short(entry.commit)} + '
        + (f'these changes:\n{indent(carried)}' if carried else 'no changes.')
    )
  return problems


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  commands = parser.add_subparsers(dest='command', required=True)

  sync_parser = commands.add_parser(
      'sync', help='Move a copy onto another upstream commit.'
  )
  sync_parser.add_argument('name', help=f'An entry of {CONFIG}.')
  sync_parser.add_argument(
      'rev', help="An upstream commit, branch or tag, e.g. 'main'."
  )

  export_parser = commands.add_parser(
      'export', help='Build a branch for an upstream PR.'
  )
  export_parser.set_defaults(sources=[])
  export_parser.add_argument('name', help=f'An entry of {CONFIG}.')
  export_parser.add_argument(
      '--pr',
      type=int,
      action=AppendSource,
      help='Export a PR of this repository (repeatable), merged or not.',
  )
  export_parser.add_argument(
      '--branch',
      action=AppendSource,
      help='Export the commits on a branch of this repository (repeatable).',
  )
  export_parser.add_argument(
      '--commit',
      action=AppendSource,
      help='Export one commit (repeatable).',
  )
  export_parser.add_argument(
      '--name',
      dest='export_name',
      help=(
          f'Export branch name, without {EXPORT_PREFIX!r} (default: pr-<n>, '
          'the branch name, or the commit; required for several sources).'
      ),
  )
  export_parser.add_argument(
      '--base',
      help=(
          'What --pr and --branch commits are counted from (default: the '
          "remote's main, fetched first)."
      ),
  )
  export_parser.add_argument(
      '--remote',
      default='origin',
      help='The remote of this repository that has the PRs (default: origin).',
  )
  export_parser.add_argument(
      '--push',
      action='store_true',
      help=f'Push the branch to the fork as {EXPORT_PREFIX}<name>.',
  )

  check_parser = commands.add_parser(
      'check', help='Check copies and list the changes they carry.'
  )
  check_parser.add_argument(
      'name', nargs='?', help=f'An entry of {CONFIG} (default: all).'
  )

  args = parser.parse_args(argv)
  if args.command == 'export' and not args.sources:
    export_parser.error('give at least one --pr, --branch or --commit.')

  try:
    os.chdir(git('rev-parse', '--show-toplevel').strip())
    entries = load_config()
    if args.command == 'sync':
      return sync(get_entry(entries, args.name), args.rev)
    if args.command == 'export':
      return export(
          get_entry(entries, args.name),
          [(kind, str(value)) for kind, value in args.sources],
          args.export_name,
          args.base,
          args.remote,
          args.push,
      )
    selected = (
        [get_entry(entries, args.name)] if args.name else list(entries.values())
    )
    return check(selected)
  except SyncError as e:
    print(f'error: {e}', file=sys.stderr)
    return 1


if __name__ == '__main__':
  sys.exit(main())
