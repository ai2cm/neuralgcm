"""Tests for sync_directory.py using throwaway git repositories.

Each test has an upstream repository, a bare fork of it (the Ai2 fork), a bare
"origin" standing in for ai2cm/neuralgcm on GitHub, and a clone of origin that
copies the upstream into external/dep.
"""

import os
import pathlib
import subprocess
import sys
import tomllib

import pytest

SCRIPT = pathlib.Path(__file__).with_name('sync_directory.py')
DIRECTORY = 'external/dep'
CONFIG = 'ai2/synced_directories.toml'
CORE = f'{DIRECTORY}/pkg/core.py'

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
  for name, text in files.items():
    path = pathlib.Path(repo, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
  git(repo, 'add', '-A')
  git(repo, 'commit', '-q', '-m', message, author=author)
  return git(repo, 'rev-parse', 'HEAD').strip()


def core(**changes):
  """Upstream's pkg/core.py, ten lines, with line N replaced by changes[lN]."""
  lines = [changes.get(f'l{i}', f'line {i}') for i in range(1, 11)]
  return '\n'.join(lines) + '\n'


def run_script(repo, *args):
  return subprocess.run(
      [sys.executable, str(SCRIPT), *args],
      cwd=repo,
      env={**os.environ, **BASE_ENV},
      capture_output=True,
      text=True,
  )


def config_entry(upstream, fork, commit_sha=''):
  return (
      '# Synced directories.\n'
      '[dep]  # the test dependency\n'
      f'directory = "{DIRECTORY}"\n'
      f'upstream = "{upstream}"\n'
      f'fork = "{fork}"\n'
      f'fork_push = "{fork}"\n'
      'branch = "main"\n'
      f'commit = "{commit_sha}"  # set by sync\n'
  )


def recorded_commit(repo):
  return tomllib.loads(read(repo, CONFIG))['dep']['commit']


def read(repo, path):
  return pathlib.Path(repo, path).read_text()


def ref(repo, name):
  return git(repo, 'rev-parse', '--verify', name).strip()


def copy_tree(repo):
  """The tree object of the copy as staged."""
  return git(repo, 'write-tree', f'--prefix={DIRECTORY}/').strip()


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
      {'pkg/core.py': core(), 'README.md': 'upstream readme\n'},
      'Initial upstream',
  )
  git(upstream, 'tag', 'v1')
  git(tmp_path, 'clone', '-q', '--bare', str(upstream), str(fork))
  git(tmp_path, 'init', '-q', '--bare', '-b', 'main', str(origin))
  git(tmp_path, 'clone', '-q', str(origin), str(repo))
  git(repo, 'checkout', '-q', '-b', 'main')
  commit(
      repo,
      {'model.py': 'model\n', CONFIG: config_entry(upstream, fork)},
      'Fork setup',
  )
  git(repo, 'push', '-q', '-u', 'origin', 'main')
  return upstream, fork, repo


@pytest.fixture
def synced(repos):
  """As repos, with upstream's main imported and committed."""
  upstream, fork, repo = repos
  result = run_script(repo, 'sync', 'dep', 'main')
  assert result.returncode == 0, result.stderr
  git(repo, 'commit', '-q', '-m', 'Copy dep')
  git(repo, 'push', '-q', 'origin', 'main')
  return upstream, fork, repo


@pytest.mark.parametrize(
    'rev, expected',
    [
        (lambda upstream: 'main', 'main'),
        (lambda upstream: 'v1', 'v1'),
        (lambda upstream: ref(upstream, 'v1')[:7], 'v1'),
    ],
    ids=['branch', 'tag', 'short-hash'],
)
def test_first_sync_imports_upstream_exactly(repos, rev, expected):
  upstream, _, repo = repos
  commit(upstream, {'pkg/core.py': core(l9='after v1')}, 'After v1')

  result = run_script(repo, 'sync', 'dep', rev(upstream))

  assert result.returncode == 0, result.stderr
  assert copy_tree(repo) == ref(upstream, f'{expected}^{{tree}}')
  assert recorded_commit(repo) == ref(upstream, f'{expected}^{{commit}}')
  config = read(repo, CONFIG)
  assert '# the test dependency' in config and '# set by sync' in config
  assert git(repo, 'diff', '--cached', '--name-only', CONFIG)


def test_first_sync_refuses_an_existing_directory(repos):
  upstream, _, repo = repos
  commit(repo, {f'{DIRECTORY}/ours.py': 'ours\n'}, 'Unrecorded copy')

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert DIRECTORY in result.stderr
  assert recorded_commit(repo) == ''
  assert read(repo, f'{DIRECTORY}/ours.py') == 'ours\n'
  assert git(repo, 'status', '--porcelain') == ''


def test_sync_keeps_our_changes_on_newer_upstream(synced):
  upstream, fork, repo = synced
  commit(repo, {CORE: core(l2='ours')}, 'Our change')
  new = commit(
      upstream,
      {'pkg/core.py': core(l9='upstream'), 'pkg/new.py': 'new\n'},
      'Upstream change',
  )

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 0, result.stderr
  assert read(repo, CORE) == core(l2='ours', l9='upstream')
  assert read(repo, f'{DIRECTORY}/pkg/new.py') == 'new\n'
  assert recorded_commit(repo) == new
  assert ref(fork, 'main') == new, 'the fork was not fast-forwarded'
  git(repo, 'commit', '-q', '-m', 'Sync dep')
  check = run_script(repo, 'check')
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
  )

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 0, result.stderr
  assert copy_tree(repo) == ref(upstream, 'main^{tree}')


def test_sync_conflict_is_left_marked_and_check_fails(synced):
  upstream, _, repo = synced
  commit(repo, {CORE: core(l2='fork edit')}, 'Our change')
  new = commit(
      upstream,
      {'pkg/core.py': core(l2='upstream edit'), 'pkg/new.py': 'new\n'},
      'Conflicting upstream change',
  )

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert CORE in result.stdout
  text = read(repo, CORE)
  assert '<<<<<<<' in text
  assert 'fork edit' in text and 'upstream edit' in text
  assert recorded_commit(repo) == new
  changed = git(repo, 'status', '--porcelain', '--untracked-files=all')
  assert changed and all(
      line[3:].startswith((f'{DIRECTORY}/', CONFIG))
      for line in changed.splitlines()
  )
  check = run_script(repo, 'check', 'dep')
  assert check.returncode == 1
  assert 'pkg/core.py' in check.stdout


def test_sync_refuses_uncommitted_changes(synced):
  upstream, fork, repo = synced
  before = recorded_commit(repo)
  fork_head = ref(fork, 'main')
  commit(upstream, {'pkg/core.py': core(l9='new')}, 'Upstream change')
  pathlib.Path(repo, CORE).write_text(core(l2='uncommitted'))

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert 'pkg/core.py' in result.stderr
  assert recorded_commit(repo) == before
  assert ref(fork, 'main') == fork_head


def test_sync_stops_before_anything_changes_when_upstream_deleted_our_file(
    synced,
):
  upstream, fork, repo = synced
  before = recorded_commit(repo)
  fork_head = ref(fork, 'main')
  commit(repo, {CORE: core(l2='ours')}, 'Our change')
  git(upstream, 'rm', '-q', 'pkg/core.py')
  git(upstream, 'commit', '-q', '-m', 'Delete core.py')

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert 'pkg/core.py' in result.stderr
  assert recorded_commit(repo) == before
  assert ref(fork, 'main') == fork_head
  assert git(repo, 'status', '--porcelain') == ''


def test_sync_refuses_a_commit_not_on_upstream(synced):
  upstream, fork, repo = synced
  before = recorded_commit(repo)
  fork_head = ref(fork, 'main')
  local = commit(repo, {'model.py': 'changed\n'}, 'A fork commit')

  result = run_script(repo, 'sync', 'dep', local)

  assert result.returncode == 1
  assert local[:7] in result.stderr and str(upstream) in result.stderr
  assert recorded_commit(repo) == before
  assert ref(fork, 'main') == fork_head


def test_sync_stops_when_fork_and_upstream_diverged(synced, tmp_path):
  upstream, fork, repo = synced
  before = recorded_commit(repo)
  other = tmp_path / 'other'
  git(tmp_path, 'clone', '-q', str(fork), str(other))
  commit(other, {'stray.txt': 'stray\n'}, 'Only on the fork')
  git(other, 'push', '-q', 'origin', 'main')
  fork_head = ref(fork, 'main')
  commit(upstream, {'pkg/core.py': core(l9='new')}, 'Upstream change')

  result = run_script(repo, 'sync', 'dep', 'main')

  assert result.returncode == 1
  assert fork_head[:7] in result.stderr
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


@pytest.mark.parametrize(
    'upstream_has_first',
    [False, True],
    ids=['all-new-upstream', 'first-already-upstream'],
)
def test_export_of_merged_pr_keeps_its_commits_and_only_the_copy(
    synced, upstream_has_first
):
  upstream, _, repo = synced
  alice, bob, _ = make_pr(
      repo,
      7,
      [
          (
              {CORE: core(l2='hook'), f'{DIRECTORY}/pkg/hook.py': 'hook\n'},
              '[core] Add a hook',
              ALICE,
          ),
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
  if upstream_has_first:
    commit(
        upstream,
        {'pkg/core.py': core(l2='hook'), 'pkg/hook.py': 'hook\n'},
        'Upstream takes the hook',
    )

  result = run_script(repo, 'export', 'dep', '--pr', '7')

  assert result.returncode == 0, result.stderr
  branch = 'export-dep/pr-7'
  expected = [
      'Alice|[core] Add a hook',
      'Bob|Fix the hook; use it in the model',
  ]
  if upstream_has_first:
    # Alice's commit adds nothing, so it is left out, and the export says so.
    expected = expected[1:]
    assert '1 commit(s) were already upstream' in result.stdout
  assert subjects(repo, f'{ref(upstream, "main")}..{branch}') == expected
  assert git(repo, 'show', f'{branch}:pkg/core.py') == core(
      l2='hook', l9='fixed'
  )
  assert git(repo, 'show', f'{branch}:pkg/hook.py') == 'hook\n'
  assert git(repo, 'show', f'{branch}:README.md') == 'upstream readme\n'
  files = git(repo, 'ls-tree', '-r', '--name-only', branch).split()
  assert sorted(files) == ['README.md', 'pkg/core.py', 'pkg/hook.py']
  # Bob's commit also changed model.py, so it is named as trimmed.
  assert bob[:7] in result.stdout and alice[:7] not in result.stdout


def test_export_of_one_commit(synced):
  upstream, _, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='first')}, 'First feature', ALICE)
  second = commit(repo, {CORE: core(l2='first', l9='second')}, 'Second', BOB)

  result = run_script(
      repo, 'export', 'dep', '--commit', second, '--name', 'second'
  )

  assert result.returncode == 0, result.stderr
  branch = 'export-dep/second'
  assert subjects(repo, f'{ref(upstream, "main")}..{branch}') == ['Bob|Second']
  assert git(repo, 'show', f'{branch}:pkg/core.py') == core(l9='second')


def test_export_push_creates_and_updates_the_fork_branch(synced):
  _, fork, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='a')}, 'Change a', ALICE)

  first = run_script(repo, 'export', 'dep', '--branch', 'feature', '--push')
  assert first.returncode == 0, first.stderr
  assert ref(fork, 'export/feature') == ref(repo, 'export-dep/feature')

  commit(repo, {CORE: core(l2='a', l9='b')}, 'Change b', BOB)
  second = run_script(repo, 'export', 'dep', '--branch', 'feature', '--push')
  assert second.returncode == 0, second.stderr
  assert subjects(fork, 'main..export/feature') == [
      'Alice|Change a',
      'Bob|Change b',
  ]


def test_export_push_keeps_a_fork_branch_changed_by_hand(synced, tmp_path):
  _, fork, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='a')}, 'Change a', ALICE)
  first = run_script(repo, 'export', 'dep', '--branch', 'feature', '--push')
  assert first.returncode == 0, first.stderr
  other = tmp_path / 'other'
  git(tmp_path, 'clone', '-q', '-b', 'export/feature', str(fork), str(other))
  by_hand = commit(other, {'pkg/review.py': 'review\n'}, 'Pushed by hand')
  git(other, 'push', '-q', 'origin', 'export/feature')
  commit(repo, {CORE: core(l2='a', l9='b')}, 'Change b', BOB)

  result = run_script(repo, 'export', 'dep', '--branch', 'feature', '--push')

  assert result.returncode == 1
  assert 'export/feature' in result.stderr
  assert ref(fork, 'export/feature') == by_hand


def test_export_conflict_writes_and_pushes_nothing(synced):
  upstream, fork, repo = synced
  git(repo, 'checkout', '-q', '-b', 'feature')
  commit(repo, {CORE: core(l2='ours')}, 'Our change', ALICE)
  commit(upstream, {'pkg/core.py': core(l2='theirs')}, 'Upstream change')

  result = run_script(repo, 'export', 'dep', '--branch', 'feature', '--push')

  assert result.returncode == 1
  assert 'Our change' in result.stderr
  assert git(repo, 'branch', '--list', 'export-dep/*') == ''
  assert git(fork, 'for-each-ref', 'refs/heads/export/') == ''


def test_export_of_a_pr_without_changes_to_the_copy_fails(synced):
  _, _, repo = synced
  make_pr(repo, 9, [({'model.py': 'only\n'}, 'Model only', CAROL)])

  result = run_script(repo, 'export', 'dep', '--pr', '9')

  assert result.returncode == 1
  assert 'PR #9' in result.stderr and DIRECTORY in result.stderr


@pytest.mark.parametrize(
    'fetched', [False, True], ids=['commit-not-here', 'commit-fetched-here']
)
def test_check_fails_when_recorded_commit_is_not_on_fork(synced, fetched):
  upstream, fork, repo = synced
  new = commit(upstream, {'pkg/core.py': core(l9='new')}, 'Upstream change')
  if fetched:
    # As after a local sync whose push to the fork failed: the commit is here,
    # but not on the fork.
    git(repo, 'fetch', '-q', str(upstream), 'main')
  pathlib.Path(repo, CONFIG).write_text(config_entry(upstream, fork, new))
  git(repo, 'commit', '-q', '-am', 'Record a commit by hand')

  result = run_script(repo, 'check')

  assert result.returncode == 1
  assert new[:7] in result.stdout


def test_check_with_no_dependencies(tmp_path):
  git(tmp_path, 'init', '-q', '-b', 'main')
  commit(tmp_path, {CONFIG: '# None yet.\n'}, 'Empty config')

  result = run_script(tmp_path, 'check')

  assert result.returncode == 0, result.stderr
  assert 'No synced directories' in result.stdout


@pytest.mark.parametrize(
    'edit, name',
    [
        (lambda text: text.replace('fork_push = ', 'push = '), 'fork_push'),
        (
            lambda text: text.replace('branch = ', 'comit = ""\nbranch = '),
            'comit',
        ),
        (lambda text: text.replace('commit = ""', 'commit = "abc"'), 'abc'),
        (
            lambda text: text.replace(f'"{DIRECTORY}"', '"../outside"'),
            '../outside',
        ),
        (
            lambda text: text.replace('commit = ""', "commit = ''"),
            'double quotes',
        ),
    ],
    ids=[
        'missing-key',
        'unknown-key',
        'short-commit',
        'outside-path',
        'single-quoted-commit',
    ],
)
def test_config_errors_name_the_problem(repos, edit, name):
  _, _, repo = repos
  config = pathlib.Path(repo, CONFIG)
  config.write_text(edit(config.read_text()))

  result = run_script(repo, 'check')

  assert result.returncode == 1
  assert name in result.stderr and 'Traceback' not in result.stderr
