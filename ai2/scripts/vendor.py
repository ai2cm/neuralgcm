#!/usr/bin/env python3
"""Keep dependencies copied into this repository in step with their upstreams.

A vendored dependency is a directory of this repository (e.g. external/fesom_jax)
holding a copy of another repository's files. ai2/vendored.toml records, for
each one, the directory, its upstream repository, an Ai2 fork of that
repository, and the upstream commit the copy is based on. The copy is always
that commit plus our own changes, so our changes are the difference between
the two.

We change the copy like any other code here, in PRs to this repository. Keep
those changes in commits of their own, with messages written for the upstream
project: `export` turns them into the commits of an upstream PR.

  sync NAME REV     Move the copy onto upstream commit REV (a commit, branch or
                    tag of the upstream repository). Our changes are reapplied
                    with a 3-way merge, and the recorded commit becomes REV;
                    the first sync of a new entry imports REV unchanged. The
                    result is staged, not committed. A conflict is left marked
                    in the files, as by `git merge`. The fork's branch is first
                    fast-forwarded to REV, so the fork keeps every commit a
                    copy has been based on, whatever happens upstream.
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

    python3 ai2/scripts/vendor.py sync fesom_jax d7e4e5d
    python3 ai2/scripts/vendor.py export fesom_jax --pr 25 --push
    python3 ai2/scripts/vendor.py check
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

CONFIG = 'ai2/vendored.toml'
KEYS = ('directory', 'upstream', 'fork', 'fork_push', 'branch', 'commit')
EXPORT_PREFIX = 'export/'
SHA = re.compile(r'[0-9a-f]{40}')
NAME = re.compile(r'[A-Za-z0-9_.-]+')
# A line git writes at the start or end of a conflict. "=======" alone is left
# out: it is a common underline in text files.
CONFLICT_MARKER = r'^(<<<<<<<|>>>>>>>)( |$)'


class VendorError(Exception):
  pass


def _run(
    args: Sequence[str], cwd: str | None = None, input: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
  return subprocess.run(
      ['git', *args], cwd=cwd, input=input, capture_output=True
  )


def git_bytes(
    *args: str, cwd: str | None = None, input: bytes | None = None
) -> bytes:
  """Runs git, raising VendorError on failure. Returns stdout unchanged."""
  proc = _run(args, cwd=cwd, input=input)
  if proc.returncode != 0:
    raise VendorError(
        f'git {" ".join(args)} failed ({proc.returncode}):\n'
        + _decode(proc.stdout + proc.stderr)
    )
  return proc.stdout


def git(*args: str, cwd: str | None = None, check: bool = True) -> str:
  """Runs git and returns its stdout as text."""
  if check:
    return _decode(git_bytes(*args, cwd=cwd))
  return _decode(_run(args, cwd=cwd).stdout)


def git_succeeds(*args: str) -> bool:
  return _run(args).returncode == 0


def _decode(output: bytes) -> str:
  return output.decode('utf-8', errors='replace')


def short(sha: str) -> str:
  return sha[:12]


def indent(text: str) -> str:
  return '\n'.join('  ' + line for line in text.splitlines())


@dataclasses.dataclass(frozen=True)
class Vendored:
  """One entry of ai2/vendored.toml."""

  name: str
  directory: str
  upstream: str
  fork: str
  fork_push: str
  branch: str
  commit: str

  def __post_init__(self):
    if not NAME.fullmatch(self.name):
      raise VendorError(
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
      raise VendorError(
          f'{CONFIG}: [{self.name}] directory = {self.directory!r} must be a '
          'relative path inside the repository with no trailing slash, e.g. '
          f'"external/{self.name}".'
      )
    for key in ('upstream', 'fork', 'fork_push', 'branch'):
      if not getattr(self, key):
        raise VendorError(f'{CONFIG}: [{self.name}] {key} is empty.')
    if self.commit and not SHA.fullmatch(self.commit):
      raise VendorError(
          f'{CONFIG}: [{self.name}] commit = {self.commit!r} must be a full '
          '40-character commit hash, or "" before the first sync.'
      )

  @property
  def _refs(self) -> str:
    return f'refs/vendored/{self.name}'

  @property
  def upstream_heads(self) -> str:
    return f'{self._refs}/upstream/heads'

  @property
  def upstream_tags(self) -> str:
    return f'{self._refs}/upstream/tags'

  @property
  def upstream_branch(self) -> str:
    """Where upstream's branch is fetched to."""
    return f'{self.upstream_heads}/{self.branch}'

  @property
  def fork_branch(self) -> str:
    """Where the fork's branch is fetched to."""
    return f'{self._refs}/fork/{self.branch}'


def load_config(path: str = CONFIG) -> dict[str, Vendored]:
  try:
    data = tomllib.loads(pathlib.Path(path).read_text())
  except FileNotFoundError:
    raise VendorError(f'{path} not found.') from None
  except tomllib.TOMLDecodeError as e:
    raise VendorError(f'{path}: {e}') from None
  entries = {}
  for name, table in data.items():
    if not isinstance(table, dict):
      raise VendorError(f'{path}: {name} must be a table, [{name}].')
    missing = [k for k in KEYS if k not in table]
    unknown = sorted(set(table) - set(KEYS))
    if missing or unknown:
      raise VendorError(
          f'{path}: [{name}] needs exactly the keys {", ".join(KEYS)}'
          + (f'; missing {", ".join(missing)}' if missing else '')
          + (f'; unknown {", ".join(unknown)}' if unknown else '')
          + '.'
      )
    not_strings = [k for k in KEYS if not isinstance(table[k], str)]
    if not_strings:
      raise VendorError(
          f'{path}: [{name}] {", ".join(not_strings)} must be strings.'
      )
    entries[name] = Vendored(name=name, **table)
  return entries


def get_entry(entries: dict[str, Vendored], name: str) -> Vendored:
  if name not in entries:
    known = ', '.join(sorted(entries)) or 'none'
    raise VendorError(f'No [{name}] in {CONFIG} (entries: {known}).')
  return entries[name]


def set_commit(name: str, sha: str, path: str = CONFIG) -> None:
  """Rewrites the `commit` line of table [name], keeping the file's comments."""
  lines = pathlib.Path(path).read_text().splitlines(keepends=True)
  table = None
  matches = []
  for i, line in enumerate(lines):
    stripped = line.split('#', 1)[0].strip()
    if stripped.startswith('['):
      table = stripped
    elif table == f'[{name}]' and re.match(r'commit\s*=', stripped):
      matches.append(i)
  if len(matches) != 1:
    raise VendorError(
        f'{path}: expected one `commit = "..."` line in [{name}], found '
        f'{len(matches)}.'
    )
  i = matches[0]
  lines[i] = re.sub(r'=\s*"[^"]*"', f'= "{sha}"', lines[i], count=1)
  pathlib.Path(path).write_text(''.join(lines))
  if load_config(path)[name].commit != sha:
    raise VendorError(f'{path}: could not record commit {sha} in [{name}].')


def fetch_upstream(v: Vendored, everything: bool) -> None:
  """Fetches upstream's branch, or all its branches and tags."""
  if everything:
    git(
        'fetch',
        '--quiet',
        '--no-tags',
        '--prune',
        v.upstream,
        f'+refs/heads/*:{v.upstream_heads}/*',
        f'+refs/tags/*:{v.upstream_tags}/*',
    )
  else:
    git(
        'fetch',
        '--quiet',
        '--no-tags',
        v.upstream,
        f'+refs/heads/{v.branch}:{v.upstream_branch}',
    )


def fetch_fork(v: Vendored) -> None:
  git(
      'fetch',
      '--quiet',
      '--no-tags',
      v.fork,
      f'+refs/heads/{v.branch}:{v.fork_branch}',
  )


def commit_exists(rev: str) -> bool:
  return git_succeeds('rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}')


def is_ancestor(ancestor: str, descendant: str) -> bool:
  return git_succeeds('merge-base', '--is-ancestor', ancestor, descendant)


def resolve_upstream(v: Vendored, rev: str) -> str:
  """Returns the commit REV names, refusing one that is not upstream's."""
  for ref in (f'{v.upstream_heads}/{rev}', f'{v.upstream_tags}/{rev}'):
    if commit_exists(ref):
      return git('rev-parse', f'{ref}^{{commit}}').strip()
  if not (re.fullmatch(r'[0-9a-f]{7,40}', rev) and commit_exists(rev)):
    raise VendorError(
        f'{rev!r} is not a branch, tag or commit of {v.upstream}.'
    )
  sha = git('rev-parse', f'{rev}^{{commit}}').strip()
  containing = git(
      'for-each-ref',
      '--contains',
      sha,
      '--format=%(refname)',
      v.upstream_heads,
      v.upstream_tags,
  )
  if not containing.strip():
    raise VendorError(
        f'{short(sha)} is not on any branch or tag of {v.upstream}.'
    )
  return sha


def require_clean(v: Vendored) -> None:
  status = git(
      'status',
      '--porcelain',
      '--untracked-files=all',
      '--',
      v.directory,
      CONFIG,
  )
  if status.strip():
    raise VendorError(
        f'Commit or discard these changes before syncing:\n{indent(status)}'
    )


@contextlib.contextmanager
def temporary_worktree(start: str) -> Iterator[str]:
  with tempfile.TemporaryDirectory(prefix='vendor-') as tmp:
    path = os.path.join(tmp, 'wt')
    git('worktree', 'add', '--quiet', '--detach', path, start)
    try:
      yield path
    finally:
      git('worktree', 'remove', '--force', path, check=False)


def tree_diff(old: str, new: str) -> bytes:
  return git_bytes('diff', '--binary', '--full-index', '--no-renames', old, new)


# sync


def sync(v: Vendored, rev: str) -> int:
  require_clean(v)
  fetch_upstream(v, everything=True)
  new = resolve_upstream(v, rev)
  fetch_fork(v)
  if v.commit and not commit_exists(v.commit):
    raise VendorError(
        f'The recorded commit {short(v.commit)} is on neither {v.upstream} '
        f'nor {v.fork}.'
    )
  if v.commit == new:
    print(f'{v.name} is already based on {short(new)}.')
    return 0
  fast_forward_fork(v, new)

  if v.commit:
    conflicts = rebase_copy(v, new)
  else:
    import_copy(v, new)
    conflicts = []
  set_commit(v.name, new)
  git('add', CONFIG)
  report_sync(v, new, conflicts)
  return 1 if conflicts else 0


def fast_forward_fork(v: Vendored, new: str) -> None:
  """Moves the fork's branch to NEW, refusing anything but a fast-forward."""
  if is_ancestor(new, v.fork_branch):
    return
  if not is_ancestor(v.fork_branch, new):
    fork_head = git('rev-parse', v.fork_branch).strip()
    raise VendorError(
        f'{v.fork} {v.branch} ({short(fork_head)}) is not an ancestor of '
        f'{short(new)}: the fork and upstream have diverged (did upstream '
        "rewrite its history?). Nothing was changed. Keep the fork's commits "
        'on another branch of the fork before moving its '
        f'{v.branch}, since earlier copies were based on them.'
    )
  git('push', '--quiet', v.fork_push, f'{new}:refs/heads/{v.branch}')
  fetch_fork(v)
  print(f'Fast-forwarded {v.fork} {v.branch} to {short(new)}.')


def import_copy(v: Vendored, new: str) -> None:
  occupied = git_succeeds(
      'rev-parse', '--verify', '--quiet', f'HEAD:{v.directory}'
  )
  occupied |= os.path.lexists(v.directory) and not (
      os.path.isdir(v.directory) and not os.listdir(v.directory)
  )
  if occupied:
    raise VendorError(
        f'{v.directory} already exists, but {CONFIG} records no commit for '
        f'[{v.name}], so it is not known which upstream commit it holds.'
    )
  git('read-tree', f'--prefix={v.directory}/', '-u', f'{new}^{{tree}}')


def rebase_copy(v: Vendored, new: str) -> list[str]:
  """Reapplies our changes to the copy onto NEW. Returns conflicted files."""
  current = git('rev-parse', '--verify', f'HEAD:{v.directory}').strip()
  ours = tree_diff(f'{v.commit}^{{tree}}', current)
  conflicts = []
  with temporary_worktree(new) as wt:
    if ours.strip():
      proc = _run(
          ['apply', '--3way', '--whitespace=nowarn'], cwd=wt, input=ours
      )
      conflicts = git('diff', '--name-only', '--diff-filter=U', cwd=wt).split()
      if proc.returncode != 0 and not conflicts:
        raise VendorError(
            f'Our changes to {v.directory} could not be reapplied onto '
            f'{short(new)}:\n{_decode(proc.stdout + proc.stderr)}'
        )
      git('add', '--all', cwd=wt)
    result = git('write-tree', cwd=wt).strip()
  change = tree_diff(current, result)
  if change.strip():
    git_bytes(
        'apply',
        '--index',
        f'--directory={v.directory}',
        '--whitespace=nowarn',
        input=change,
    )
  return conflicts


def staged_tree(v: Vendored) -> str:
  return git('write-tree', f'--prefix={v.directory}/').strip()


def carried_changes(v: Vendored, commit: str) -> str:
  return git(
      'diff', '--stat=100', f'{commit}^{{tree}}', staged_tree(v)
  ).rstrip()


def report_sync(v: Vendored, new: str, conflicts: Sequence[str]) -> None:
  old = short(v.commit) if v.commit else 'nothing'
  print(f'{v.name}: {old} -> {short(new)} ({v.upstream})')
  carried = carried_changes(v, new)
  print(
      f'Changes we carry relative to {short(new)}:\n{indent(carried)}'
      if carried
      else f'{v.directory} is exactly upstream at {short(new)}.'
  )
  if conflicts:
    paths = '\n'.join(f'{v.directory}/{c}' for c in conflicts)
    print(
        f'\nConflicts, left marked in:\n{indent(paths)}\n'
        'Resolve them and `git add` the files; `make check_vendored` fails '
        'while markers remain.\nTo abandon this sync instead:\n'
        f'  git restore --source=HEAD --staged --worktree -- {v.directory} '
        f'{CONFIG}'
    )
  changed = git(
      'diff', '--cached', '--name-only', '--', f'{v.directory}/pyproject.toml'
  )
  if changed.strip():
    print(
        f'\n{v.directory}/pyproject.toml changed: run `make lock` and commit '
        'ai2/uv.lock with this sync.'
    )
  print(
      '\nThe result is staged: review it with `git diff --cached`, test it '
      'and commit it.'
  )


# export


class _AppendSource(argparse.Action):
  """Collects --pr, --branch and --commit in the order they are given."""

  def __call__(self, parser, namespace, values, option_string=None):
    namespace.sources = [*namespace.sources, (self.dest, values)]


def export(
    v: Vendored,
    sources: Sequence[tuple[str, str]],
    name: str | None,
    base: str | None,
    remote: str,
    push: bool,
) -> int:
  if not v.commit:
    raise VendorError(f'[{v.name}] has not been synced yet; nothing to export.')
  name = name or default_export_name(sources)
  if base is None:
    git('fetch', '--quiet', '--no-tags', remote, 'main')
    base = f'refs/remotes/{remote}/main'
  commits = collect_commits(v, sources, base, remote)
  fetch_upstream(v, everything=False)
  onto = v.upstream_branch

  with tempfile.TemporaryDirectory(prefix='vendor-patches-') as tmp:
    patches = []
    for i, commit in enumerate(commits, 1):
      patch = pathlib.Path(tmp, f'{i:04d}.patch')
      patch.write_bytes(
          git_bytes(
              'format-patch',
              '-1',
              '--stdout',
              '--keep-subject',
              f'--relative={v.directory}',
              commit,
              '--',
              v.directory,
          )
      )
      patches.append(str(patch))
    with temporary_worktree(onto) as wt:
      proc = _run(['am', '--3way', '--keep', '--quiet', *patches], cwd=wt)
      if proc.returncode != 0:
        git('am', '--abort', cwd=wt, check=False)
        raise VendorError(
            f'The commits do not apply to {v.upstream} {v.branch}; nothing '
            f'was written or pushed:\n{_decode(proc.stdout + proc.stderr)}\n'
            'Upstream has probably changed the same lines, or a commit '
            'depends on one that is not exported with it.'
        )
      head = git('rev-parse', 'HEAD', cwd=wt).strip()

  local = f'export-{v.name}/{name}'
  git('branch', '--force', local, head)
  report_export(v, commits, onto, local)
  remote_branch = f'{EXPORT_PREFIX}{name}'
  if push:
    push_export(v, head, remote_branch)
  print_pr_command(v, remote_branch, pushed=push)
  return 0


def default_export_name(sources: Sequence[tuple[str, str]]) -> str:
  if len(sources) != 1:
    raise VendorError('Give --name for an export from several sources.')
  kind, value = sources[0]
  if kind == 'pr':
    return f'pr-{value}'
  if kind == 'branch':
    return value.removeprefix('refs/heads/')
  return short(git('rev-parse', f'{value}^{{commit}}').strip())


def collect_commits(
    v: Vendored,
    sources: Sequence[tuple[str, str]],
    base: str,
    remote: str,
) -> list[str]:
  """The non-merge commits to export, oldest first within each source."""
  commits = []
  for kind, value in sources:
    if kind == 'pr':
      ref = f'refs/vendored/pull/{value}'
      git(
          'fetch',
          '--quiet',
          '--no-tags',
          remote,
          f'+refs/pull/{value}/head:{ref}',
      )
      found = commits_touching(v, f'{base}..{ref}')
      label = f'PR #{value}'
    elif kind == 'branch':
      found = commits_touching(v, f'{base}..{value}')
      label = f'branch {value}'
    else:
      sha = git('rev-parse', '--verify', f'{value}^{{commit}}').strip()
      if len(git('rev-list', '--parents', '-1', sha).split()) > 2:
        raise VendorError(
            f'{short(sha)} is a merge commit; export its parents.'
        )
      found = [sha] if touches_directory(v, sha) else []
      label = f'commit {short(sha)}'
    if not found:
      raise VendorError(
          f'{label} has no commits that change {v.directory}/'
          + (f' (relative to {base}).' if kind != 'commit' else '.')
      )
    commits += [c for c in found if c not in commits]
  return commits


def commits_touching(v: Vendored, rev_range: str) -> list[str]:
  return git(
      'rev-list', '--reverse', '--no-merges', rev_range, '--', v.directory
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


def touches_directory(v: Vendored, commit: str) -> bool:
  return bool(changed_paths(commit, v.directory))


def touches_outside(v: Vendored, commit: str) -> bool:
  return bool(changed_paths(commit, '.', f':(exclude){v.directory}'))


def report_export(
    v: Vendored, commits: Sequence[str], onto: str, local: str
) -> None:
  exported = git('log', '--reverse', '--format=%h %an: %s', f'{onto}..{local}')
  print(
      f'Built {local}: {len(commits)} commit(s) from this repository, on '
      f'{v.upstream} {v.branch} ({short(git("rev-parse", onto).strip())}):\n'
      f'{indent(exported)}'
  )
  dropped = len(commits) - len(exported.splitlines())
  if dropped:
    print(f'{dropped} commit(s) were already upstream and were left out.')
  mixed = [c for c in commits if touches_outside(v, c)]
  if mixed:
    subjects = '\n'.join(
        git('log', '-1', '--format=%h %s', c).strip() for c in mixed
    )
    print(
        f'\nThese commits also changed files outside {v.directory}/. Only '
        'their changes to it were exported, with their messages unchanged; '
        f'check that the messages suit upstream:\n{indent(subjects)}'
    )
  stat = git('diff', '--stat=100', onto, local).rstrip()
  print(f'\nFiles changed relative to upstream:\n{indent(stat)}')


def push_export(v: Vendored, head: str, remote_branch: str) -> None:
  ref = f'refs/heads/{remote_branch}'
  existing = git('ls-remote', v.fork_push, ref).split()
  expected = existing[0] if existing else ''
  git(
      'push',
      '--quiet',
      f'--force-with-lease={ref}:{expected}',
      v.fork_push,
      f'{head}:{ref}',
  )
  print(f'\nPushed {remote_branch} to {v.fork_push}.')


def github_repo(url: str) -> str | None:
  """'owner/name' for a GitHub URL, else None."""
  for prefix in ('git@github.com:', 'https://github.com/'):
    if url.startswith(prefix):
      return url.removeprefix(prefix).removesuffix('.git')
  return None


def print_pr_command(v: Vendored, remote_branch: str, pushed: bool) -> None:
  upstream, fork = github_repo(v.upstream), github_repo(v.fork_push)
  if not (upstream and fork):
    return
  action = 'Open' if pushed else 'Push it with --push, then open'
  print(
      f'\n{action} the upstream PR with:\n'
      f'  gh pr create --repo {upstream} --base {v.branch} '
      f'--head {fork.split("/")[0]}:{remote_branch}'
  )


# check


def check(entries: Sequence[Vendored]) -> int:
  if not entries:
    print(f'No vendored dependencies in {CONFIG}.')
    return 0
  failed = False
  for v in entries:
    problems = check_entry(v)
    if problems:
      failed = True
      print(f'{v.name}: FAILED')
      for problem in problems:
        print(indent(f'- {problem}'))
  return 1 if failed else 0


def check_entry(v: Vendored) -> list[str]:
  """Checks one entry, printing what it carries. Returns its problems."""
  if not v.commit:
    return [
        f'no recorded commit: run `make sync_vendored NAME={v.name} '
        'REV=<upstream commit>`.'
    ]
  if not git('ls-files', '--', v.directory).strip():
    return [f'{v.directory} is not in the repository.']
  problems = []
  fetch_fork(v)
  if not (commit_exists(v.commit) and is_ancestor(v.commit, v.fork_branch)):
    problems.append(
        f'the recorded commit {short(v.commit)} is not on {v.fork} '
        f'{v.branch}. `make sync_vendored` fast-forwards the fork; otherwise '
        'push the commit there.'
    )
  markers = git(
      'grep',
      '--cached',
      '-l',
      '-E',
      CONFLICT_MARKER,
      '--',
      v.directory,
      check=False,
  )
  if markers.strip():
    problems.append(f'conflict markers left in:\n{indent(markers)}')
  if git('ls-files', '--unmerged', '--', v.directory).strip():
    problems.append(f'{v.directory} has unmerged files; resolve and add them.')
  elif commit_exists(v.commit):
    carried = carried_changes(v, v.commit)
    print(
        f'{v.name}: {v.directory}/ = {v.upstream} at {short(v.commit)} + '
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
      action=_AppendSource,
      help='Export a PR of this repository (repeatable), merged or not.',
  )
  export_parser.add_argument(
      '--branch',
      action=_AppendSource,
      help='Export the commits on a branch of this repository (repeatable).',
  )
  export_parser.add_argument(
      '--commit',
      action=_AppendSource,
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
  except VendorError as e:
    print(f'error: {e}', file=sys.stderr)
    return 1


if __name__ == '__main__':
  sys.exit(main())
