"""Which version of the code a run uses, recorded with its checkpoints.

A checkpoint restores only into the code that saved it, or code with the same
model and training state. Recording the git commit with each checkpoint lets
that code be found again.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess

from absl import logging


@dataclasses.dataclass(frozen=True)
class CodeVersion:
  """The git commit of the code, and whether the code differs from it.

  Attributes:
    commit: Hash of the commit checked out, or None if the code is not in a
      git repository.
    dirty: Whether files differ from `commit` or are untracked, in the
      repository or its submodules. None if `commit` is.
  """

  commit: str | None
  dirty: bool | None

  def metadata(self) -> dict[str, str | bool | None]:
    """Returns the version as checkpoint metadata."""
    return {'git_commit': self.commit, 'git_dirty': self.dirty}


def _git(directory: str, *args: str) -> str | None:
  """Output of `git` with `args` in `directory`, or None if it fails."""
  try:
    result = subprocess.run(
        ['git', *args],
        cwd=directory,
        capture_output=True,
        text=True,
        check=True,
    )
  except (OSError, subprocess.CalledProcessError):
    return None
  return result.stdout.strip()


def code_version(directory: str) -> CodeVersion:
  """Returns the version of the code in the git repository of `directory`.

  Args:
    directory: A directory of the code, anywhere in its repository.
  """
  commit = _git(directory, 'rev-parse', 'HEAD')
  status = None if commit is None else _git(directory, 'status', '--porcelain')
  if commit is None or status is None:
    logging.warning(
        'No git commit found for the code in %s; checkpoints will not record'
        ' the code that saved them.',
        directory,
    )
    return CodeVersion(commit=None, dirty=None)
  return CodeVersion(commit=commit, dirty=bool(status))


def this_code_version() -> CodeVersion:
  """Returns the version of the code of this package."""
  return code_version(os.path.dirname(os.path.abspath(__file__)))
