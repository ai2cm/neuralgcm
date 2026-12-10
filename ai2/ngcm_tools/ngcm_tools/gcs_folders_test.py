"""Tests of gs:// folders through etils with folder markers, on a stand-in for gcsfs."""

from etils import epath
from etils.epath import gpath
import pytest

from ngcm_tools import gcs_folders


class _ObjectStore:
  """gcsfs as seen through etils: object names only, folders inferred from them.

  As gcsfs does, a path is a folder if some object name starts with `path/`, and listing a folder that holds a
  `path/` marker object returns the folder itself among its entries.
  """

  def __init__(self):
    self.objects: dict[str, bytes] = {}

  def _key(self, path: str) -> str:
    return path.removeprefix('gs://')

  def isdir(self, path: str) -> bool:
    prefix = self._key(path).rstrip('/') + '/'
    return any(name.startswith(prefix) for name in self.objects)

  def exists(self, path: str) -> bool:
    return self._key(path).rstrip('/') in self.objects or self.isdir(path)

  def listdir(self, path: str, detail: bool = False) -> list[str]:
    del detail
    folder = self._key(path).rstrip('/')
    entries = set()
    for name in self.objects:
      if name.startswith(folder + '/'):
        rest = name[len(folder) + 1 :]
        entries.add(folder if rest == '' else f'{folder}/{rest.split("/")[0]}')
    return sorted(entries)

  def pipe_file(self, path: str, data: bytes) -> None:
    self.objects[self._key(path)] = data

  def invalidate_cache(self, path: str | None = None) -> None:
    del path


@pytest.fixture
def store(monkeypatch):
  store = _ObjectStore()
  monkeypatch.setitem(
      gpath._PREFIX_TO_BACKEND, 'gs', gpath._PREFIX_TO_BACKEND['gs']
  )  # restored after the test
  monkeypatch.setattr(gpath, '_GCS_BACKENDS', gpath._GCS_BACKENDS)
  monkeypatch.setattr(gcs_folders._BACKEND, 'fs', lambda path: store)
  gcs_folders.use_folder_markers()
  return store


def test_a_made_folder_exists_while_empty(store):
  # orbax makes its checkpoint folders with mode 0o775 and then checks they exist before writing into them.
  folder = epath.Path('gs://bucket/run/checkpoints/metadata')
  folder.mkdir(parents=True, exist_ok=True, mode=0o775)
  assert folder.exists() and folder.is_dir()
  assert epath.Path('gs://bucket/run').is_dir()


def test_listing_a_made_folder_shows_only_its_contents(store):
  folder = epath.Path('gs://bucket/run/checkpoints')
  folder.mkdir(parents=True, exist_ok=True)
  (folder / '000020').mkdir(mode=0o775)
  (folder / 'metadata').mkdir()
  assert sorted(p.name for p in folder.iterdir()) == ['000020', 'metadata']


def test_mkdir_keeps_its_errors(store):
  folder = epath.Path('gs://bucket/run/checkpoints')
  with pytest.raises(FileNotFoundError):
    folder.mkdir()
  folder.mkdir(parents=True)
  with pytest.raises(FileExistsError):
    folder.mkdir(parents=True)
  folder.mkdir(parents=True, exist_ok=True)
