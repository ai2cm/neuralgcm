"""Build a store of 6-hour-mean ERA5 radiative and turbulent fluxes on TL63.

Output grid, time axis and chunking match Google's TL63 ERA5 stores, e.g.
gs://neuralgcm/datasets/era5_surface/
1979-to-20260303_128x64_gauss_surface_stride6h.zarr. Those stores carry ERA5's
flux fields as the 1-hour accumulation (J m**-2) ending at each 6-hourly time,
not as a 6-hour mean; this store has the 6-hour mean.

How Google built its stores (verified by reproducing them, see `--check`):
source ARCO-ERA5 (`SOURCE` below), regridded with
`dinosaur.horizontal_interpolation.ConservativeRegridder` from the 0.25 deg
equiangular-with-poles grid to the 128x64 Gaussian grid, and
`total_precipitation_6hr` at time t is the sum of the hourly accumulations
ending at t-5h, ..., t, i.e. the window (t-6h, t].

Each output value at time t is the mean flux over (t-6h, t]: the sum of the six
ERA5 hourly accumulations ending at t-5h, ..., t, divided by 21600 s, in
W m**-2. ERA5's sign convention is kept: positive downward (so the net
thermal fluxes and the latent and sensible heat fluxes are mostly negative).
Conservative regridding is linear, so the six hours are summed (in float64) on
the source grid and regridded once. NaN source pixels (rare, isolated) are
skipped in the regridding, as by ConservativeRegridder(skipna=True).

The output store is created with the full time axis, then filled in blocks of
`TIME_CHUNK` output times (one output chunk each). Blocks whose chunks all exist
are skipped, so a killed run is resumed by rerunning the same command.

Pilot (one month, plus a block every 3 blocks through 2020 for the seasonal
cycle), then the full build:

    python era5_flux_6h.py --output gs://.../pilot.zarr \\
        --start 2020-01-01 --stop 2020-01-31T18 --check
    python era5_flux_6h.py --output gs://.../pilot.zarr \\
        --start 2020-01-01 --stop 2020-12-31T18 --block-stride 3 --check
    python era5_flux_6h.py --output gs://.../store.zarr
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import logging
import multiprocessing
import os
import time as time_lib

from dinosaur import horizontal_interpolation
from dinosaur import spherical_harmonic
from dinosaur import xarray_utils
import fsspec
import numcodecs
import numpy as np
import pandas as pd
import xarray
import zarr

SOURCE = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
REFERENCE = (
    'gs://neuralgcm/datasets/era5_surface/'
    '1979-to-20260303_128x64_gauss_surface_stride6h.zarr'
)
FIELDS = (
    'surface_solar_radiation_downwards',
    'surface_thermal_radiation_downwards',
    'surface_net_solar_radiation',
    'surface_net_thermal_radiation',
    'toa_incident_solar_radiation',
    'top_net_solar_radiation',
    'top_net_thermal_radiation',
    'surface_latent_heat_flux',
    'surface_sensible_heat_flux',
)
# Fields compared with the reference store by --check.
CHECK_FIELDS = (
    'surface_solar_radiation_downwards',
    'surface_thermal_radiation_downwards',
    'toa_incident_solar_radiation',
)
HOURS_PER_STEP = 6
SECONDS_PER_STEP = HOURS_PER_STEP * 3600
TIME_CHUNK = 48  # as in the reference store
# More NaN than this in a block's hourly source data is an error.
MAX_SOURCE_NAN_FRACTION = 1e-5
TIME_COORD_CHUNK = 34458  # as in the reference store
TIME_UNITS = 'hours since 1979-01-01 00:00:00'
COMPRESSOR = numcodecs.Blosc(
    cname='lz4', clevel=5, shuffle=numcodecs.Blosc.SHUFFLE
)
ANON = {'token': 'anon'}


def open_source() -> xarray.Dataset:
  return xarray.open_zarr(
      SOURCE, chunks=None, storage_options=ANON, decode_timedelta=False
  )


def open_reference() -> xarray.Dataset:
  return xarray.open_zarr(REFERENCE, chunks=None, storage_options=ANON)


def make_regridder(
    source: xarray.Dataset, reference: xarray.Dataset
) -> horizontal_interpolation.ConservativeRegridder:
  """The regridder Google's stores were built with (no NaNs in these fields)."""
  source_grid = spherical_harmonic.Grid(
      latitude_nodes=source.sizes['latitude'],
      longitude_nodes=source.sizes['longitude'],
      latitude_spacing=xarray_utils.infer_latitude_spacing(source.latitude),
      longitude_offset=xarray_utils.infer_longitude_offset(source.longitude),
  )
  target_grid = spherical_harmonic.Grid(
      latitude_nodes=reference.sizes['latitude'],
      longitude_nodes=reference.sizes['longitude'],
      latitude_spacing=xarray_utils.infer_latitude_spacing(reference.latitude),
      longitude_offset=xarray_utils.infer_longitude_offset(reference.longitude),
  )
  for name, grid in [
      ('latitude', target_grid.latitudes),
      ('longitude', target_grid.longitudes),
  ]:
    np.testing.assert_allclose(
        np.rad2deg(grid), reference[name].values, atol=1e-6
    )
  return horizontal_interpolation.ConservativeRegridder(
      source_grid, target_grid, skipna=False
  )


class Regrid:
  """Conservative regridding in float64 with the dinosaur regridder's weights.

  Maps (time, latitude, longitude) source arrays with descending latitude, as
  stored in ARCO-ERA5, to (time, longitude, latitude) target arrays.
  """

  def __init__(self, regridder: horizontal_interpolation.ConservativeRegridder):
    self.lon_weights = np.asarray(regridder.lon_weights, np.float64)
    self.lat_weights = np.asarray(regridder.lat_weights, np.float64)

  def _mean(self, field: np.ndarray) -> np.ndarray:
    out = np.matmul(self.lat_weights, field)  # (time, lat_out, lon_in)
    return np.matmul(out, self.lon_weights.T)  # (time, lat_out, lon_out)

  def __call__(self, field: np.ndarray) -> np.ndarray:
    """Regrids, skipping NaN like ConservativeRegridder(skipna=True)."""
    field = np.asarray(field, np.float64)[:, ::-1, :]  # ascending latitude
    valid = ~np.isnan(field)
    if valid.all():
      out = self._mean(field)
    else:
      out = self._mean(np.where(valid, field, 0)) / self._mean(valid)
    return out.transpose(0, 2, 1)


def output_times(reference: xarray.Dataset) -> pd.DatetimeIndex:
  times = pd.DatetimeIndex(reference.time.values)
  expected = pd.date_range(times[0], times[-1], freq=f'{HOURS_PER_STEP}h')
  if not times.equals(expected):
    raise ValueError('reference time axis is not contiguous 6-hourly')
  return times


def field_attrs(source: xarray.Dataset, name: str) -> dict[str, str]:
  src = source[name].attrs
  return {
      'long_name': src['long_name'],
      'short_name': src['short_name'],
      'units': 'W m**-2',
      'cell_methods': 'time: mean (interval: 6 hours, window: (t-6h, t])',
      'sign_convention': 'positive downward (ERA5)',
  }


def global_attrs(source: xarray.Dataset, git_sha: str | None) -> dict[str, str]:
  return {
      'description': (
          '6-hour-mean ERA5 surface and top-of-atmosphere fluxes. The value at'
          ' time t is the mean over (t-6h, t]: the sum of the six ERA5 hourly'
          ' accumulations ending at t-5h, ..., t (J m**-2), divided by 21600 s.'
          ' Positive downward, as in ERA5.'
      ),
      'source': SOURCE,
      'source_last_updated': str(source.attrs.get('last_updated')),
      'source_valid_time_stop': str(source.attrs.get('valid_time_stop')),
      'source_valid_time_stop_era5t': str(
          source.attrs.get('valid_time_stop_era5t')
      ),
      'regridding': (
          'dinosaur.horizontal_interpolation.ConservativeRegridder (weights;'
          ' applied in float64), 0.25 deg equiangular with poles -> 128x64'
          ' Gaussian (TL63); NaN source pixels skipped (skipna=True)'
      ),
      'grid_and_time_axis_from': REFERENCE,
      'code': 'ai2cm/neuralgcm ai2/scripts/data/era5_flux_6h.py',
      'code_commit': git_sha or 'unknown',
      'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
  }


def create_store(output: str, git_sha: str | None) -> None:
  """Creates the output store with metadata and coordinates, no data."""
  source = open_source()
  reference = open_reference()
  times = output_times(reference)
  shape = (
      len(times),
      reference.sizes['longitude'],
      reference.sizes['latitude'],
  )
  import dask.array  # pylint: disable=g-import-not-at-top

  data_vars = {
      name: (
          ('time', 'longitude', 'latitude'),
          dask.array.zeros(shape, np.float32, chunks=(TIME_CHUNK, -1, -1)),
          field_attrs(source, name),
      )
      for name in FIELDS
  }
  template = xarray.Dataset(
      data_vars,
      coords={
          'time': times.values,
          'longitude': reference.longitude.values,
          'latitude': reference.latitude.values,
      },
      attrs=global_attrs(source, git_sha),
  )
  encoding = {
      name: {
          'chunks': (TIME_CHUNK,) + shape[1:],
          'compressors': (COMPRESSOR,),
          'dtype': 'float32',
      }
      for name in FIELDS
  }
  encoding['time'] = {
      'units': TIME_UNITS,
      'calendar': 'proleptic_gregorian',
      'dtype': 'int64',
      'chunks': (TIME_COORD_CHUNK,),
      'compressors': (COMPRESSOR,),
  }
  for name in ('longitude', 'latitude'):
    encoding[name] = {'compressors': (COMPRESSOR,)}
  template.to_zarr(
      output, compute=False, mode='w-', zarr_format=2, encoding=encoding
  )
  logging.info('created %s with %d times', output, len(times))


def done_blocks(output: str) -> set[int]:
  """Blocks whose chunks exist for every field."""
  fs, root = fsspec.core.url_to_fs(output)
  done = None
  for name in FIELDS:
    keys = {os.path.basename(p) for p in fs.ls(f'{root}/{name}', detail=False)}
    blocks = {
        int(k.split('.')[0])
        for k in keys
        if k.endswith('.0.0') and k[0].isdigit()
    }
    done = blocks if done is None else done & blocks
  return done or set()


def network_rx_bytes() -> int | None:
  try:
    with open('/proc/net/dev') as f:
      lines = f.readlines()[2:]
  except OSError:
    return None
  return sum(
      int(line.split(':')[1].split()[0])
      for line in lines
      if not line.strip().startswith('lo:')
  )


_WORKER: dict[str, object] = {}


def _init_worker(concurrency: int) -> None:
  zarr.config.set({'async.concurrency': concurrency})
  source = open_source()
  reference = open_reference()
  _WORKER['source'] = source
  _WORKER['reference'] = reference
  _WORKER['regrid'] = Regrid(make_regridder(source, reference))
  _WORKER['source_times'] = pd.DatetimeIndex(source.time.values)


def process_block(
    output: str, block: int, times: pd.DatetimeIndex, check: bool
) -> dict[str, object]:
  """Computes and writes one output chunk of TIME_CHUNK times."""
  start = time_lib.time()
  source: xarray.Dataset = _WORKER['source']
  reference: xarray.Dataset = _WORKER['reference']
  regrid: Regrid = _WORKER['regrid']
  source_times: pd.DatetimeIndex = _WORKER['source_times']

  i0, i1 = block * TIME_CHUNK, min((block + 1) * TIME_CHUNK, len(times))
  block_times = times[i0:i1]
  first_hour = block_times[0] - pd.Timedelta(hours=HOURS_PER_STEP - 1)
  h0 = source_times.get_loc(first_hour)
  h1 = h0 + len(block_times) * HOURS_PER_STEP
  if source_times[h1 - 1] != block_times[-1]:
    raise ValueError(f'source hours do not line up for block {block}')

  out = {}
  check_stats = {}
  nan_counts = {}
  for name in FIELDS:
    hourly = source[name].isel(time=slice(h0, h1)).values  # (hours, lat, lon)
    nan_count = int(np.isnan(hourly).sum())
    if nan_count:
      # ARCO-ERA5 has isolated NaN pixels in a few hours (e.g. 1 of 1038240
      # in slhf at 2020-01-11T07). They are left out of the conservative mean
      # of their target cell for that 6-hour window.
      nan_counts[name] = nan_count
      if nan_count > MAX_SOURCE_NAN_FRACTION * hourly.size:
        raise ValueError(f'{nan_count} NaN in source {name}, block {block}')
    hourly = hourly.reshape(
        (len(block_times), HOURS_PER_STEP) + hourly.shape[1:]
    )
    summed = hourly.sum(axis=1, dtype=np.float64)
    out[name] = (regrid(summed) / SECONDS_PER_STEP).astype(np.float32)
    if check and name in CHECK_FIELDS:
      # The reference stores the 1-hour accumulation ending at each time.
      mine = regrid(hourly[:, -1])
      ref = reference[name].isel(time=slice(i0, i1)).values.astype(np.float64)
      # nanmax: the reference is NaN wherever a source pixel is.
      check_stats[name] = float(
          np.nanmax(np.abs(mine - ref)) / np.nanmax(np.abs(ref))
      )
    del hourly, summed

  ds = xarray.Dataset(
      {k: (('time', 'longitude', 'latitude'), v) for k, v in out.items()}
  )
  ds.to_zarr(output, region={'time': slice(i0, i1)}, mode='r+')
  return {
      'block': block,
      'first_time': str(block_times[0]),
      'last_time': str(block_times[-1]),
      'seconds': round(time_lib.time() - start, 1),
      'check_max_rel_diff': check_stats,
      'source_nan_pixels': nan_counts,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--output', required=True)
  parser.add_argument('--start', help='first output time to include')
  parser.add_argument('--stop', help='last output time to include')
  parser.add_argument(
      '--block-stride', type=int, default=1, help='process every n-th block'
  )
  parser.add_argument('--workers', type=int, default=8)
  parser.add_argument(
      '--concurrency', type=int, default=64, help='GCS reads per worker'
  )
  parser.add_argument(
      '--check',
      action='store_true',
      help='compare regridded hourly fields with the reference store',
  )
  parser.add_argument('--git-sha', default=os.environ.get('GIT_SHA'))
  args = parser.parse_args()
  logging.basicConfig(
      level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s'
  )

  reference = open_reference()
  times = output_times(reference)
  if not fsspec.core.url_to_fs(args.output)[0].exists(
      args.output.rstrip('/') + '/.zmetadata'
  ):
    create_store(args.output, args.git_sha)

  n_blocks = -(-len(times) // TIME_CHUNK)
  first = (
      0
      if args.start is None
      else times.searchsorted(pd.Timestamp(args.start)) // TIME_CHUNK
  )
  last = (
      n_blocks - 1
      if args.stop is None
      else (times.searchsorted(pd.Timestamp(args.stop), side='right') - 1)
      // TIME_CHUNK
  )
  blocks = list(range(first, last + 1, args.block_stride))
  done = done_blocks(args.output)
  todo = [b for b in blocks if b not in done]
  logging.info(
      '%d blocks selected (%s to %s), %d already done, %d to do',
      len(blocks),
      times[blocks[0] * TIME_CHUNK],
      times[min((blocks[-1] + 1) * TIME_CHUNK, len(times)) - 1],
      len(blocks) - len(todo),
      len(todo),
  )

  rx0, t0 = network_rx_bytes(), time_lib.time()
  results = []
  ctx = multiprocessing.get_context('spawn')
  with concurrent.futures.ProcessPoolExecutor(
      args.workers,
      mp_context=ctx,
      initializer=_init_worker,
      initargs=(args.concurrency,),
  ) as pool:
    futures = [
        pool.submit(process_block, args.output, b, times, args.check)
        for b in todo
    ]
    for future in concurrent.futures.as_completed(futures):
      result = future.result()
      results.append(result)
      elapsed = time_lib.time() - t0
      rx = network_rx_bytes()
      logging.info(
          'done %s (%d/%d, %.0f s elapsed%s)',
          json.dumps(result),
          len(results),
          len(todo),
          elapsed,
          '' if rx is None else f', {(rx - rx0) / elapsed / 1e6:.0f} MB/s in',
      )

  elapsed = time_lib.time() - t0
  rx = network_rx_bytes()
  checks = [r['check_max_rel_diff'] for r in results if r['check_max_rel_diff']]
  summary = {
      'blocks': len(results),
      'output_times': sum(
          min((r['block'] + 1) * TIME_CHUNK, len(times))
          - r['block'] * TIME_CHUNK
          for r in results
      ),
      'seconds': round(elapsed, 1),
      'bytes_received': None if rx is None else rx - rx0,
      'check_max_rel_diff': (
          {k: max(c[k] for c in checks) for k in CHECK_FIELDS}
          if checks
          else None
      ),
      'source_nan_pixels': {
          k: sum(r['source_nan_pixels'].get(k, 0) for r in results)
          for k in FIELDS
      },
  }
  logging.info('summary %s', json.dumps(summary))


if __name__ == '__main__':
  main()
