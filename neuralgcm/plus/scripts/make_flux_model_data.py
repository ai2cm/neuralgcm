"""Writes the scale tables of a surface and top-of-atmosphere flux operator.

Usage::

  python -m neuralgcm.plus.scripts.make_flux_model_data FLUXES OUTPUT_DIR

`FLUXES` is the ERA5 store of 6-hour-mean fluxes (W m**-2) on the model's
nodal grid. `OUTPUT_DIR` is a local directory or an fsspec URL such as a
`gs://` path. The script writes there, for the variables of `VARIABLES`:

* `{prefix}_means.nc`, `{prefix}_stds.nc`: the area-weighted mean and standard
  deviation over the globe and over sampled times, which a `surface` operator
  reads as its `means` and `stds` tables.
* `{prefix}_loss.nc`: loss scales, the inverse of the standard deviations, so
  that each flux's CRPS is in units of its standard deviation.

`prefix` is `surface_and_toa_flux` by default. Files of other names in
`OUTPUT_DIR`, such as those of `make_demo_model_data`, are left as they are.

The demo's scale tables (`make_demo_model_data`) are constants of the demo
configuration, whose loss scales are about the inverse CRPS of 6-hour
forecasts of a trained model. Fluxes have no such constants, and no trained
model to take a CRPS from, so their scales are statistics of the data.

Times are sampled as `--sample_chunks` whole chunks of the store's time
dimension, drawn without replacement from those inside `--start` to `--end`
with seed `--seed`, so that each chunk read is used whole. A chunk of 48
6-hourly times covers 12 days, every time of day.
"""

from collections.abc import Mapping, Sequence
import posixpath

from absl import app
from absl import flags
import fsspec
from neuralgcm.plus import model_data as model_data_lib
import numpy as np
import xarray

# The fluxes a flux operator predicts: ERA5's, positive downward. The store's
# toa_incident_solar_radiation is a forcing rather than a prediction.
VARIABLES = (
    'surface_solar_radiation_downwards',
    'surface_thermal_radiation_downwards',
    'surface_net_solar_radiation',
    'surface_net_thermal_radiation',
    'surface_latent_heat_flux',
    'surface_sensible_heat_flux',
    'top_net_solar_radiation',
    'top_net_thermal_radiation',
)

_START = flags.DEFINE_string('start', '1979', 'First time sampled.')
_END = flags.DEFINE_string('end', '2023', 'Last time sampled.')
_SAMPLE_CHUNKS = flags.DEFINE_integer(
    'sample_chunks', 96, 'Number of time chunks of the store sampled.'
)
_SEED = flags.DEFINE_integer('seed', 0, 'Seed of the sampled chunks.')
_PREFIX = flags.DEFINE_string(
    'prefix', 'surface_and_toa_flux', 'Prefix of the names of the files.'
)


def sample_times(
    dataset: xarray.Dataset,
    start: str,
    end: str,
    chunks: int,
    seed: int,
) -> xarray.Dataset:
  """Returns `chunks` whole time chunks of `dataset` inside `start` to `end`.

  Args:
    dataset: Data with a `time` dimension, opened from zarr so that its
      variables' encodings give their chunks.
    start: First time sampled.
    end: Last time sampled, which like `start` includes the whole period it
      names.
    chunks: Number of chunks.
    seed: Seed of the draw.
  """
  sizes = {dataset[k].encoding['chunks'][0] for k in VARIABLES}
  if len(sizes) != 1:
    raise ValueError(f'Variables have time chunks of several sizes: {sizes}.')
  (size,) = sizes
  # Positions of the times inside `start` to `end`.
  window = dataset.indexes['time'].slice_indexer(start, end)
  starts = [
      i
      for i in range(0, dataset.sizes['time'], size)
      if i >= window.start and i + size <= window.stop
  ]
  if len(starts) < chunks:
    raise ValueError(
        f'Only {len(starts)} chunks are inside {start} to {end}, fewer than'
        f' {chunks}.'
    )
  drawn = np.sort(np.random.default_rng(seed).choice(starts, chunks, False))
  indices = np.concatenate([np.arange(i, i + size) for i in drawn])
  return dataset[list(VARIABLES)].isel(time=indices)


def statistics(
    dataset: xarray.Dataset,
) -> tuple[dict[str, float], dict[str, float]]:
  """Returns the area-weighted mean and standard deviation of each variable.

  Statistics are over all of `dataset`'s times and its longitude-latitude
  grid, with each grid cell weighted by the cosine of its latitude.

  Raises:
    ValueError: If a variable has non-finite values.
  """
  latitude = dataset['latitude']
  weights = latitude.copy(data=np.cos(np.deg2rad(latitude.values)))
  means, stds = {}, {}
  for name in VARIABLES:
    values = dataset[name].astype(np.float64)
    if not np.isfinite(values).all():
      raise ValueError(f'{name} has non-finite values.')
    weighted = values.weighted(weights)
    dims = ('time', 'longitude', 'latitude')
    means[name] = float(weighted.mean(dims))
    stds[name] = float(
        np.sqrt(((values - means[name]) ** 2).weighted(weights).mean(dims))
    )
  return means, stds


def scale_tables(
    means: Mapping[str, float], stds: Mapping[str, float], prefix: str
) -> dict[str, xarray.Dataset]:
  """Returns the means, standard deviations and loss scales, by file stem."""
  table = model_data_lib.scale_table
  return {
      f'{prefix}_means': table(dict(means), {}, 'sigma'),
      f'{prefix}_stds': table(dict(stds), {}, 'sigma'),
      f'{prefix}_loss': table(
          {k: 1 / v for k, v in stds.items()}, {}, 'pressure'
      ),
  }


def write(output_dir: str, tables: Mapping[str, xarray.Dataset]) -> None:
  """Writes each of `tables` as `{name}.nc` in `output_dir`, overwriting none."""
  for name, dataset in tables.items():
    path = posixpath.join(output_dir, f'{name}.nc')
    fs, fs_path = fsspec.core.url_to_fs(path)
    if fs.exists(fs_path):
      raise FileExistsError(f'{path} exists; choose another --prefix.')
    with fsspec.open(path, 'wb') as f:
      # netCDF3, which `model_data` reads from file objects with scipy, as
      # `make_demo_model_data` writes.
      f.write(dataset.to_netcdf(engine='scipy'))  # pyrefly: ignore[missing-attribute]


def main(argv: Sequence[str]) -> None:
  if len(argv) != 3:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.scripts.make_flux_model_data'
        ' FLUXES OUTPUT_DIR'
    )
  _, fluxes_path, output_dir = argv
  dataset = xarray.open_zarr(fluxes_path, chunks=None)
  sample = sample_times(
      dataset, _START.value, _END.value, _SAMPLE_CHUNKS.value, _SEED.value
  ).load()
  means, stds = statistics(sample)
  tables = scale_tables(means, stds, _PREFIX.value)
  for name in VARIABLES:
    print(f'{name}: mean {means[name]:.4g}, std {stds[name]:.4g} W m**-2')
  print(
      f'From {sample.sizes["time"]} times, {str(sample.time.values[0])[:10]}'
      f' to {str(sample.time.values[-1])[:10]}.'
  )
  write(output_dir, tables)


if __name__ == '__main__':
  app.run(main)
