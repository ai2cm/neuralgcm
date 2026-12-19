"""Writes the model data of the demo configuration.

Usage::

  python -m neuralgcm.plus.scripts.make_demo_model_data SURFACE OUTPUT_DIR

`SURFACE` is the ERA5 surface zarr store the demo trains on, on the model's
nodal grid. `OUTPUT_DIR` is a local directory or an fsspec URL such as a
`gs://` path. The script writes there:

* `surface.nc`: the surface geopotential and land/sea mask of `SURFACE`, which
  the demo sets its orography and land/sea mask features from.
* `{name}.nc` for each table of `scale_tables`: the demo's hardcoded output and
  loss scales.

`configs/demo.yaml` reads these files as its `model_data`. The scales are the
demo configuration module's private constants, which this script exists to
export.
"""

from collections.abc import Mapping, Sequence
import posixpath

from absl import app
import fsspec
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import xarray

SURFACE_FILE = 'surface.nc'


def scale_tables() -> dict[str, xarray.Dataset]:
  """The demo's output and loss scales, by the names `demo.yaml` uses."""
  table = model_data_lib.scale_table
  return {
      'physics_tendency': table(
          demo._SIGMA_TENDENCY_SCALAR_STDS,
          demo._SIGMA_TENDENCY_VERTICAL_STDS,
          'sigma',
      ),
      'assimilation_correction': table(
          demo._SIGMA_CORRECTION_SCALAR_STDS,
          demo._SIGMA_CORRECTION_VERTICAL_STDS,
          'sigma',
      ),
      'pressure_correction': table(
          demo._PRESSURE_CORRECTION_SCALAR_STDS,
          demo._PRESSURE_CORRECTION_VERTICAL_STDS,
          'pressure',
      ),
      'surface_means': table(demo._SURFACE_STATE_MEANS, {}, 'sigma'),
      'surface_stds': table(demo._SURFACE_STATE_STDS, {}, 'sigma'),
      'pressure_loss': table({}, demo._PRESSURE_LOSS_NORM_PROFILES, 'pressure'),
      'surface_loss': table(demo._SURFACE_LOSS_NORM_SCALES, {}, 'pressure'),
      'precip_loss': table(demo._PRECIP_LOSS_NORM_SCALES, {}, 'pressure'),
  }


def static_surface(dataset: xarray.Dataset) -> xarray.Dataset:
  """The fields of `dataset` model data reads, without a `time` dimension.

  ERA5 stores repeat static fields at every time. Such a field is taken at the
  first time, after checking it equals its value at the last time.

  Args:
    dataset: ERA5 surface data.

  Returns:
    The surface fields model data selects, see `ModelData.from_datasets`.
  """
  if 'time' not in dataset.dims:
    return model_data_lib.ModelData.from_datasets(dataset, {}).surface
  first = dataset.isel(time=0, drop=True)
  surface = model_data_lib.ModelData.from_datasets(first, {}).surface
  last = dataset.isel(time=-1, drop=True)
  for key, values in surface.data_vars.items():
    if not np.array_equal(values.values, last[key].values, equal_nan=True):
      raise ValueError(f'Surface field {key!r} changes with time.')
  return surface


def write(
    output_dir: str,
    surface: xarray.Dataset,
    scales: Mapping[str, xarray.Dataset],
) -> None:
  """Writes `surface` and each of `scales` as netCDF files in `output_dir`."""
  files = {SURFACE_FILE: surface} | {f'{k}.nc': v for k, v in scales.items()}
  for name, dataset in files.items():
    with fsspec.open(posixpath.join(output_dir, name), 'wb') as f:
      # `fsspec.open` gives a list of files only for glob paths.
      # netCDF3, which `model_data` reads from file objects with scipy. The
      # default engine writes netCDF4 if netCDF4 is installed, and reading
      # that from a file object needs h5netcdf.
      data = dataset.to_netcdf(engine='scipy')
      f.write(data)  # pyrefly: ignore[missing-attribute]


def main(argv: Sequence[str]) -> None:
  if len(argv) != 3:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.scripts.make_demo_model_data'
        ' SURFACE OUTPUT_DIR'
    )
  _, surface_path, output_dir = argv
  dataset = xarray.open_zarr(surface_path, chunks=None)
  write(output_dir, static_surface(dataset), scale_tables())


if __name__ == '__main__':
  app.run(main)
