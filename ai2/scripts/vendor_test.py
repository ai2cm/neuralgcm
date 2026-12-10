"""Tests for vendor.py using throwaway git repositories.

Each test has an upstream repository, a bare fork of it (the Ai2 fork), a bare
"origin" standing in for ai2cm/neuralgcm on GitHub, and a clone of origin that
vendors the upstream at external/dep.
"""

import os
import pathlib
import subprocess
import sys
import tomllib

import pytest

SCRIPT = pathlib.Path(__file__).with_name('vendor.py')
DIRECTORY = 'external/dep'
CORE = f'{DIRECTORY}/pkg/core.py'

UPSTREAM_DEV = ('Upstream Dev', 'dev@upstream.org')
FORK_DEV = ('Fork Dev', 'dev@allenai.org')
ALICE = ('Alice', 'alice@allenai.org')
BOB = ('Bob', 'bob@allenai.org')
CAROL = ('Carol', 'carol@allenai.org')

BASE_ENV = {
    'GIT_COMMITTER_NAME': 'Committer',
    'GIT_COMMITTER_EMAIL': 'committer@allenai.org',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
}


def git(cwd, *args, author=FORK_DEV):
  env = {
      **os.environ,
      **BASE_ENV,
      'GIT_AUTHOR_NAME': author[0],
      'GIT_AUTHOR_EMAIL': author[1],
  }
  return subprocess.run(
      ['git', *args],
      cwd=cwd,
      env=env,
      check=True,
      capture_output=True,
      text=True,
  ).stdout


def commit(repo, files, message, author=FORK_DEV):
  for path, content in files.items():
    p = pathlib.Path(repo, path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
      p.write_bytes(content)
    else:
      p.write_text(content)
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', message, author=author)
  return git(repo, 'rev-parse', 'HEAD').strip()


def core(**changes):
  """Upstream's pkg/core.py, ten lines, with line N replaced by changes[lN]."""
  lines = [changes.get(f'l{i}', f'line {i}') for i in range(1, 11)]
  return '\n'.join(lines) + '\n'


def vendor(repo, *args):
  return subprocess.run(
      [sys.executable, str(SCRIPT), *args],
      cwd=repo,
      env={**os.environ, **BASE_ENV},
      capture_output=True,
      text=True,
  )


def config_entry(upstream, fork, commit_sha=''):
  return (
      '# Vendored dependencies.\n'
      '[dep]  # the test dependency\n'
      f'directory = "{DIRECTORY}"\n'
      f'upstream = "{upstream}"\n'
      f'fork = "{fork}"\n'
      f'fork_push = "{fork}"\n'
      'branch = "main"\n'
      f'commit = "{commit_sha}"  # set by sync\n'
  )


def recorded_commit(repo):
  text = pathlib.Path(repo, 'ai2/vendored.toml').read_text()
  return tomllib.loads(text)['dep']['commit']


def read(repo, path):
  return pathlib.Path(repo, path).read_text()


def ref(repo, name):
  return git(repo, 'rev-parse', '--verify', name).strip()


def subjects(repo, rev_range):
  return git(
      repo, 'log', '--reverse', '--format=%an|%s', rev_range
  ).splitlines()


@pytest.fixture
def repos(tmp_path):
  """(upstream, fork, repo): repo has an entry for upstream, not yet synced."""
  upstream = tmp_path / 'upstream'
  fork = tmp_path / 'fork.git'
  origin = tmp_path / 'origin.git'
  repo = tmp_path / 'repo'
  upstream.mkdir()
  git(upstream, 'init', '-q', '-b', 'main')
  commit(
      upstream,
      {
          'pkg/core.py': core(),
          'README.md': 'upstream readme\n',
          'data/mesh.bin': bytes(range(256)) * 4,
      },
      'Initial upstream',
      author=UPSTREAM_DEV,
  )
  git(tmp_path, 'clone', '-q', '--bare', str(upstream), str(fork))
  git(tmp_path, 'init', '-q', '--bare', '-b', 'main', str(origin))
  git(tmp_path, 'clone', '-q', str(origin), str(repo))
  git(repo, 'checkout', '-q', '-b', 'main')
  commit(
      repo,
      {
          'model.py': 'model\n',
          'ai2/vendored.toml': config_entry(upstream, fork),
      },
      'Fork setup',
  )
  git(repo, 'push', '-q', '-u', 'origin', 'main')
  return upstream, fork, repo


@pytest.fixture
def synced(repos):
  """As repos, with upstream's main imported and committed."""
  upstream, fork, repo = repos
  result = vendor(repo, 'sync', 'dep', 'main')
  assert result.returncode == 0, result.stderr
  git(repo, 'commit', '-q', '-m', 'Vendor dep')
  git(repo, 'push', '-q', 'origin', 'main')
  return upstream, fork, repo


def test_first_sync_imports_upstream_exactly(repos):
  upstream, _, repo = repos

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 0, result.stderr
  upstream_tree = ref(upstream, 'main^{tree}')
  assert git(repo, 'write-tree', f'--prefix={DIRECTORY}/').strip() == (
      upstream_tree
  )
  assert pathlib.Path(repo, DIRECTORY, 'data/mesh.bin').read_bytes() == (
      pathlib.Path(upstream, 'data/mesh.bin').read_bytes()
  )
  assert recorded_commit(repo) == ref(upstream, 'main')
  config = read(repo, 'ai2/vendored.toml')
  assert '# the test dependency' in config and '# set by sync' in config
  assert git(repo, 'diff', '--cached', '--name-only', 'ai2/vendored.toml')


def test_sync_keeps_our_changes_on_newer_upstream(synced):
  upstream, fork, repo = synced
  commit(repo, {CORE: core(l2='ours')}, 'Our change')
  new = commit(
      upstream,
      {'pkg/core.py': core(l9='upstream'), 'pkg/new.py': 'new\n'},
      'Upstream change',
      author=UPSTREAM_DEV,
  )

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 0, result.stderr
  assert read(repo, CORE) == core(l2='ours', l9='upstream')
  assert read(repo, f'{DIRECTORY}/pkg/new.py') == 'new\n'
  assert recorded_commit(repo) == new
  assert ref(fork, 'main') == new, 'the fork was not fast-forwarded'
  git(repo, 'commit', '-q', '-m', 'Sync dep')
  check = vendor(repo, 'check')
  assert check.returncode == 0, check.stdout + check.stderr
  assert 'pkg/core.py' in check.stdout
  assert 'pkg/new.py' not in check.stdout


def test_sync_drops_a_change_upstream_has_merged(synced):
  upstream, _, repo = synced
  commit(repo, {CORE: core(l2='ours')}, 'Our change')
  commit(
      upstream,
      {'pkg/core.py': core(l2='ours'), 'pkg/new.py': 'new\n'},
      'Merge our change, and more',
      author=UPSTREAM_DEV,
  )

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 0, result.stderr
  assert git(repo, 'write-tree', f'--prefix={DIRECTORY}/').strip() == ref(
      upstream, 'main^{tree}'
  )
  git(repo, 'commit', '-q', '-m', 'Sync dep')
  check = vendor(repo, 'check')
  assert check.returncode == 0, check.stdout + check.stderr
  assert 'no changes' in check.stdout


def test_sync_conflict_is_left_marked_and_check_fails(synced):
  upstream, _, repo = synced
  before = recorded_commit(repo)
  commit(repo, {CORE: core(l2='ours')}, 'Our change')
  new = commit(
      upstream,
      {'pkg/core.py': core(l2='theirs'), 'pkg/new.py': 'new\n'},
      'Conflicting upstream change',
      author=UPSTREAM_DEV,
  )

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert CORE in result.stdout
  text = read(repo, CORE)
  assert '<<<<<<<' in text and 'ours' in text and 'theirs' in text
  assert recorded_commit(repo) == new
  check = vendor(repo, 'check', 'dep')
  assert check.returncode == 1
  assert 'conflict markers' in check.stdout and 'pkg/core.py' in check.stdout

  # The abandon command the sync prints restores the previous state.
  git(
      repo,
      'restore',
      '--source=HEAD',
      '--staged',
      '--worktree',
      '--',
      DIRECTORY,
      'ai2/vendored.toml',
  )
  assert recorded_commit(repo) == before
  assert read(repo, CORE) == core(l2='ours')
  assert git(repo, 'status', '--porcelain', '--untracked-files=all') == ''


def test_sync_refuses_uncommitted_changes(synced):
  _, _, repo = synced
  pathlib.Path(repo, CORE).write_text(core(l2='uncommitted'))

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert 'pkg/core.py' in result.stderr


def test_sync_refuses_a_commit_not_on_upstream(synced):
  upstream, _, repo = synced
  before = recorded_commit(repo)
  local = commit(repo, {'model.py': 'changed\n'}, 'A fork commit')

  result = vendor(repo, 'sync', 'dep', local)

  assert result.returncode == 1
  assert local[:12] in result.stderr and str(upstream) in result.stderr
  assert recorded_commit(repo) == before


def test_sync_stops_when_fork_and_upstream_diverged(synced, tmp_path):
  upstream, fork, repo = synced
  before = recorded_commit(repo)
  other = tmp_path / 'other'
  git(tmp_path, 'clone', '-q', str(fork), str(other))
  commit(other, {'stray.txt': 'stray\n'}, 'Only on the fork')
  git(other, 'push', '-q', 'origin', 'main')
  fork_head = ref(fork, 'main')
  commit(upstream, {'pkg/core.py': core(l9='new')}, 'Upstream change')

  result = vendor(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert 'diverged' in result.stderr
  assert ref(fork, 'main') == fork_head
  assert recorded_commit(repo) == before
  assert git(repo, 'status', '--porcelain') == ''


def make_pr(repo, number, commits):
  """Pushes a branch of commits as PR `number`, squash-merges it into main
  and deletes the branch, as GitHub does. Returns the PR's commits."""
  git(repo, 'checkout', '-q', '-b', f'pr-{number}')
  shas = [
      commit(repo, files, message, author) for files, message, author in commits
  ]
  git(repo, 'push', '-q', 'origin', f'HEAD:refs/pull/{number}/head')
  git(repo, 'checkout', '-q', 'main')
  git(repo, 'merge', '-q', '--squash', f'pr-{number}')
  git(repo, 'commit', '-q', '-m', f'PR {number} (#{number})')
  git(repo, 'branch', '-q', '-D', f'pr-{number}')
  git(repo, 'push', '-q', 'origin', 'main')
  return shas


def test_export_of_merged_pr_keeps_its_commits_and_only_the_copy(synced):
  upstream, _, repo = synced
  make_pr(
      repo,
      7,
      [
          ({CORE: core(l2='hook')}, '[core] Add a hook', ALICE),
          (
              {CORE: core(l2='hook', l9='fixed'), 'model.py': 'uses hook\n'},
              'Fix the hook; use it in the model',
              BOB,
          ),
          ({'model.py': 'more\n'}, 'Model only', CAROL),
      ],
  )
  commit(repo, {f'{DIRECTORY}/README.md': 'later\n'}, 'Later change (#8)')
  git(repo, 'push', '-q', 'origin', 'main')

  result = vendor(repo, 'export', 'dep', '--pr', '7')

  assert result.returncode == 0, result.stderr
  branch = 'export-dep/pr-7'
  assert subjects(repo, f'refs/vendored/dep/upstream/heads/main..{branch}') == [
      'Alice|[core] Add a hook',
      'Bob|Fix the hook; use it in the model',
  ]
  assert git(repo, 'show', f'{branch}:pkg/core.py') == core(
      l2='hook', l9='fixed'
  )
  assert git(repo, 'show', f'{branch}:README.md') == 'upstream readme\n'
  files = git(repo, 'ls-tree', '-r', '--name-only', branch).split()
  assert sorted(files) == ['README.md', 'data/mesh.bin', 'pkg/core.py']
  assert 'Fix the hook' in result.stdout.split('outside')[1]


def test_export_of_one_commit(synced):
  _, _, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='first')}, 'First feature', ALICE)
  second = commit(repo, {CORE: core(l2='first', l9='second')}, 'Second', BOB)

  result = vendor(repo, 'export', 'dep', '--commit', second, '--name', 'second')

  assert result.returncode == 0, result.stderr
  branch = 'export-dep/second'
  assert subjects(repo, f'refs/vendored/dep/upstream/heads/main..{branch}') == [
      'Bob|Second'
  ]
  assert git(repo, 'show', f'{branch}:pkg/core.py') == core(l9='second')


def test_export_push_creates_and_updates_the_fork_branch(synced):
  _, fork, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='a')}, 'Change a', ALICE)

  first = vendor(repo, 'export', 'dep', '--branch', 'feature', '--push')
  assert first.returncode == 0, first.stderr
  assert ref(fork, 'export/feature') == ref(repo, 'export-dep/feature')

  commit(repo, {CORE: core(l2='a', l9='b')}, 'Change b', BOB)
  second = vendor(repo, 'export', 'dep', '--branch', 'feature', '--push')
  assert second.returncode == 0, second.stderr
  assert subjects(fork, 'main..export/feature') == [
      'Alice|Change a',
      'Bob|Change b',
  ]


def test_export_conflict_writes_and_pushes_nothing(synced):
  upstream, fork, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='ours')}, 'Our change', ALICE)
  commit(upstream, {'pkg/core.py': core(l2='theirs')}, 'Upstream change')

  result = vendor(repo, 'export', 'dep', '--branch', 'feature', '--push')

  assert result.returncode == 1
  assert 'Our change' in result.stderr
  assert git(repo, 'branch', '--list', 'export-dep/*') == ''
  assert git(fork, 'ls-remote', str(fork), 'refs/heads/export/*') == ''


def test_export_of_a_pr_without_changes_to_the_copy_fails(synced):
  _, _, repo = synced
  make_pr(repo, 9, [({'model.py': 'only\n'}, 'Model only', CAROL)])

  result = vendor(repo, 'export', 'dep', '--pr', '9')

  assert result.returncode == 1
  assert 'PR #9' in result.stderr and DIRECTORY in result.stderr


def test_check_fails_when_recorded_commit_is_not_on_fork(synced):
  upstream, fork, repo = synced
  new = commit(upstream, {'pkg/core.py': core(l9='new')}, 'Upstream change')
  config = pathlib.Path(repo, 'ai2/vendored.toml')
  config.write_text(config_entry(upstream, fork, new))
  git(repo, 'commit', '-q', '-am', 'Record a commit by hand')

  result = vendor(repo, 'check')

  assert result.returncode == 1
  assert new[:12] in result.stdout and 'not on' in result.stdout


def test_check_with_no_dependencies(tmp_path):
  git(tmp_path, 'init', '-q', '-b', 'main')
  commit(tmp_path, {'ai2/vendored.toml': '# None yet.\n'}, 'Empty config')

  result = vendor(tmp_path, 'check')

  assert result.returncode == 0, result.stderr
  assert 'No vendored dependencies' in result.stdout


@pytest.mark.parametrize(
    'edit, message',
    [
        (lambda c: c.replace('fork_push = ', 'push = '), 'fork_push'),
        (lambda c: c.replace('commit = ""', 'commit = "abc"'), "'abc'"),
        (
            lambda c: c.replace(f'"{DIRECTORY}"', '"../outside"'),
            "'../outside'",
        ),
    ],
)
def test_config_errors_name_the_problem(repos, edit, message):
  _, _, repo = repos
  config = pathlib.Path(repo, 'ai2/vendored.toml')
  config.write_text(edit(config.read_text()))

  result = vendor(repo, 'check')

  assert result.returncode == 1
  assert message in result.stderr
