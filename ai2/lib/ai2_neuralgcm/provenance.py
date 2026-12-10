"""The source a run runs, as git records it.

The source is this repository's checkout, which includes the coordax, dinosaur
and terrax submodules under `external/` (`SUBMODULES`). `source_states` gives
the commit and uncommitted changes of the checkout and of each submodule, for a
run's record, and `source_problems` what keeps that record from rebuilding the
source: changes that are not committed and pushed. The checkout's own state
covers its submodules': git reports a submodule at a commit other than the one
the checkout pins, or with changes of its own, as a change to the checkout.
`source_record` gives both, refusing a run whose record would not rebuild its
source unless it is allowed to be unreproducible.
"""

from collections.abc import Mapping
import hashlib
import os
import pathlib
import subprocess
from typing import Any

from ai2_neuralgcm import tracking

# the key of this repository's checkout in `source_states`
REPOSITORY = 'neuralgcm'
# the submodules under external/, by package name
SUBMODULES = ('coordax', 'dinosaur', 'terrax')


def _repository_root() -> pathlib.Path:
  """The root of the checkout this package is imported from."""
  here = pathlib.Path(__file__).resolve().parent
  return pathlib.Path(
      subprocess.run(
          ['git', '-C', str(here), 'rev-parse', '--show-toplevel'],
          check=True,
          capture_output=True,
          text=True,
      ).stdout.strip()
  )


def source_state(directory: str | os.PathLike[str]) -> dict[str, Any]:
  """The git state of the checkout at `directory`.

  Returns:
    Its `commit` and `branch` (`HEAD` when detached); whether it is `dirty`,
    with changes to tracked files or untracked files; whether its commit is
    `pushed`, on a branch of a remote as of its last fetch or push; and
    `uncommitted_sha256`, a hash of its uncommitted changes, untracked files
    included, which tells apart checkouts with different changes on the same
    commit, such as clones with different patches applied.

  Raises:
    RuntimeError: `directory` is not in a git checkout.
  """

  def git(*arguments: str) -> bytes:
    try:
      return subprocess.run(
          ['git', '-C', str(directory), *arguments],
          check=True,
          capture_output=True,
      ).stdout
    except subprocess.CalledProcessError as error:
      raise RuntimeError(
          f'cannot read the git state of {directory}:'
          f' {error.stderr.decode().strip()}'
      ) from error

  uncommitted = hashlib.sha256(git('diff', 'HEAD', '--binary'))
  # a patch's new files are untracked, as `git apply` leaves them
  untracked = git('ls-files', '--others', '--exclude-standard', '-z')
  for name in sorted(filter(None, untracked.split(b'\0'))):
    uncommitted.update(b'\0' + name + b'\0')
    uncommitted.update(pathlib.Path(directory, name.decode()).read_bytes())
  return {
      'commit': git('rev-parse', 'HEAD').decode().strip(),
      'branch': git('rev-parse', '--abbrev-ref', 'HEAD').decode().strip(),
      'dirty': bool(git('status', '--porcelain').strip()),
      'pushed': bool(git('branch', '--remotes', '--contains', 'HEAD').strip()),
      'uncommitted_sha256': uncommitted.hexdigest(),
  }


def source_states() -> dict[str, dict[str, Any]]:
  """The git state of this repository's checkout and of each submodule."""
  root = _repository_root()
  states = {REPOSITORY: source_state(root)}
  for name in SUBMODULES:
    states[name] = source_state(root / 'external' / name)
  return states


def source_problems(states: Mapping[str, Mapping[str, Any]]) -> list[str]:
  """What keeps a run's record from rebuilding the source it ran.

  Args:
    states: the source's state, as `source_states` gives it.

  Returns:
    Each problem, with how to fix it; none if the record rebuilds the source.
  """
  problems = []
  repository = states[REPOSITORY]
  if repository['dirty']:
    problems.append(
        'this repository has uncommitted changes or untracked files, or a'
        ' submodule off its pinned commit: commit them, ignore them in'
        ' .gitignore, or run `git submodule update`'
    )
  if not repository['pushed']:
    problems.append(
        f"this repository's commit {repository['commit']} is on no remote"
        ' branch: push it'
    )
  return problems


def source_record(
    allow_unreproducible: bool,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
  """The source's state and its problems, for a run allowed to start.

  Raises:
    RuntimeError: the record does not rebuild the source, and
      `allow_unreproducible` is False.
  """
  states = source_states()
  problems = source_problems(states)
  if problems and not allow_unreproducible:
    raise RuntimeError(
        "the run's record would not rebuild the source it runs:\n  "
        + '\n  '.join(problems)
        + '\nFix these, or pass --allow-unreproducible for a run tagged'
        f' {tracking.UNREPRODUCIBLE_TAG!r}.'
    )
  return states, problems
