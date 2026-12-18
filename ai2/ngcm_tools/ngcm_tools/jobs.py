"""What the inference scripts of ai2/scripts/evaluation share: their logging, writing files locally or to gs://, and
naming the training run a checkpoint's wandb run is grouped under."""

import argparse
import logging
import pathlib
import tempfile

from etils import epath
from ngcm_tools import tracking
import wandb
import xarray

# the wandb group of Google's released NeuralGCM
RELEASED_GROUP = 'google-released'


def log_progress() -> None:
  """Logs at INFO, quieting the libraries that log every file and request."""
  logging.basicConfig(
      level=logging.INFO,
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
      force=True,
  )
  for name in (
      'absl',
      'orbax',
      'jax',
      'fsspec',
      'gcsfs',
      'google',
      'urllib3',
      'asyncio',
  ):
    logging.getLogger(name).setLevel(logging.WARNING)


def write_netcdf(dataset: xarray.Dataset, path: str) -> None:
  """Writes `dataset` to `path`, local or gs://, through a local file."""
  with tempfile.TemporaryDirectory() as directory:
    local = pathlib.Path(directory, 'out.nc')
    dataset.to_netcdf(local)
    target = epath.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(local.read_bytes())


def read_netcdf(path: str) -> xarray.Dataset:
  """The netCDF file at `path`, local or gs://, read into memory through a local file."""
  with tempfile.TemporaryDirectory() as directory:
    local = pathlib.Path(directory, 'in.nc')
    local.write_bytes(epath.Path(path).read_bytes())
    with xarray.open_dataset(local) as dataset:
      return dataset.load()


def write_text(text: str, path: str) -> None:
  """Writes `text` to `path`, local or gs://."""
  target = epath.Path(path)
  target.parent.mkdir(parents=True, exist_ok=True)
  target.write_text(text)


def training_run_id(checkpoints_dir: str) -> str | None:
  """The wandb run id the training run directory (`checkpoints_dir`'s parent) keeps, if it keeps one."""
  path = epath.Path(checkpoints_dir.rstrip('/')).parent / tracking.RUN_ID_FILE
  return path.read_text().strip() if path.exists() else None


def wandb_group(
    args: argparse.Namespace,
    run_id: str | None,
    entity: str,
    project: str,
) -> str:
  """The wandb group of a checkpoint's run: `args.group`, else `RELEASED_GROUP` for `args.released` or
  `args.released_v2`, else the name of the training run whose wandb id is `run_id`.
  """
  if args.group:
    return args.group
  if args.released or args.released_v2:
    return RELEASED_GROUP
  if run_id is None:
    raise ValueError(
        f'{args.checkpoints_dir} keeps no wandb run id beside it: give the'
        " training run's name with --group"
    )
  return wandb.Api().run(f'{entity}/{project}/{run_id}').name
