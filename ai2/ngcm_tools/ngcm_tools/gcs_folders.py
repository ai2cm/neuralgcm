"""Folders on gs:// for etils without TensorFlow, for checkpoints written to GCS.

etils sends gs:// paths to TensorFlow's gfile when TensorFlow is installed and
to fsspec (gcsfs) otherwise. GCS has no folders, only object names, and the two
differ in how they fake them: gfile treats a created folder as existing, while
gcsfs's makedirs writes nothing, so an empty folder never exists. Orbax, written
against gfile, makes folders and then checks they exist ("Root Metadata
directory is not initialized"); terrax and orbax also make them with mode
0o775, which etils' fsspec backend refuses.

`use_folder_markers()` gives gs:// paths a backend that, on mkdir/makedirs,
ignores the mode and writes an empty `<folder>/` object, the marker the GCS
console writes for its folders, which gcsfs reads as an existing folder.
Listing a folder leaves the folder's own marker out. Other schemes are
untouched. Depends only on etils.
"""

import os
import posixpath

from etils.epath import backend as backend_lib
from etils.epath import gpath


class _FolderMarkerBackend(backend_lib._FileSystemSpecBackend):  # pylint: disable=protected-access
  """etils' fsspec backend with folder markers on gs:// and modes ignored."""

  def makedirs(self, path, *, exist_ok=False, mode=None) -> None:
    del mode  # object stores have no file modes
    path = os.fspath(path).rstrip('/')
    if self.exists(path):
      if exist_ok and self.isdir(path):
        return
      raise FileExistsError(f'{path} already exists')
    # A marker is only needed on the deepest folder: gcsfs reads every prefix
    # of an object name as a folder.
    self._write_marker(path)

  def mkdir(self, path, *, exist_ok=False, mode=None) -> None:
    path = os.fspath(path).rstrip('/')
    parent = posixpath.dirname(path)
    if not self.isdir(parent):
      raise FileNotFoundError(f'parent folder {parent} does not exist')
    self.makedirs(path, exist_ok=exist_ok, mode=mode)

  def listdir(self, path) -> list[str]:
    own = os.fspath(path).rstrip('/').removeprefix('gs://')
    entries = self.fs(path).listdir(path, detail=False)
    return [
        os.path.basename(p)
        for p in entries
        if p.rstrip('/') != own and not p.endswith('~')
    ]

  def _write_marker(self, path: str) -> None:
    fs = self.fs(path)
    fs.pipe_file(path + '/', b'')
    fs.invalidate_cache(path)


_BACKEND = _FolderMarkerBackend()


def use_folder_markers() -> None:
  """Sends etils' gs:// paths to the folder-marker backend.

  This takes effect when TensorFlow isn't installed; with it, etils uses gfile.
  """
  gpath._PREFIX_TO_BACKEND['gs'] = _BACKEND  # pylint: disable=protected-access
  gpath._GCS_BACKENDS = gpath._GCS_BACKENDS | {_BACKEND}  # pylint: disable=protected-access
