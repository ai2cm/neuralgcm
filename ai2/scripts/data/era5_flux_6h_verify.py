"""Verifies a store built by era5_flux_6h.py.

1. Every output chunk exists and has no NaN; area-weighted global means of
   every field at every time are computed and summarized (annual means, and
   the monthly cycle of a few years spread over the record).
2. At sample times spread over the record, the stored 6-hour means are
   recomputed independently from ARCO-ERA5 (dinosaur's ConservativeRegridder
   on each hour, then summed), and the regridded hourly accumulation ending at
   each time is compared with Google's reference store.

    python era5_flux_6h_verify.py --output gs://.../store.zarr
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os

from dinosaur import xarray_utils
import era5_flux_6h as build
import numpy as np
import pandas as pd
import xarray

DEFAULT_YEARS = (1979, 1990, 2000, 2010, 2020, 2025)
DEFAULT_SAMPLE_TIMES = (
    '1979-01-01T00',
    '1985-04-17T06',
    '1992-08-03T12',
    '1999-11-21T18',
    '2006-02-28T00',
    '2012-06-15T06',
    '2018-09-30T12',
    '2023-12-31T18',
    '2026-01-15T06',
    '2026-03-03T18',
)


def block_global_means(
    store: xarray.Dataset, weights: np.ndarray, block: int
) -> tuple[int, dict[str, int], dict[str, np.ndarray]]:
  sl = slice(block * build.TIME_CHUNK, (block + 1) * build.TIME_CHUNK)
  nans, means = {}, {}
  for name in build.FIELDS:
    x = store[name].isel(time=sl).values.astype(np.float64)
    nans[name] = int(np.isnan(x).sum())
    means[name] = (x.mean(axis=1) * weights).sum(axis=1)
  return block, nans, means


def check_completeness(
    output: str, workers: int, results_dir: str
) -> pd.DataFrame:
  store = xarray.open_zarr(output, chunks=None)
  times = pd.DatetimeIndex(store.time.values)
  weights = np.cos(np.deg2rad(store.latitude.values))
  weights = weights / weights.sum()
  n_blocks = -(-len(times) // build.TIME_CHUNK)
  missing = sorted(set(range(n_blocks)) - build.done_blocks(output))
  logging.info('blocks: %d, missing chunks in %d', n_blocks, len(missing))
  if missing:
    logging.error('blocks with missing chunks: %s', missing[:20])

  means = {name: np.full(len(times), np.nan) for name in build.FIELDS}
  nan_blocks = {}
  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    futures = [
        pool.submit(block_global_means, store, weights, b)
        for b in range(n_blocks)
    ]
    for future in concurrent.futures.as_completed(futures):
      block, nans, block_means = future.result()
      if any(nans.values()):
        nan_blocks[block] = {k: v for k, v in nans.items() if v}
      for name, values in block_means.items():
        i0 = block * build.TIME_CHUNK
        means[name][i0 : i0 + len(values)] = values
  logging.info(
      'NaN values: %d in %d blocks (first blocks: %s)',
      sum(sum(v.values()) for v in nan_blocks.values()),
      len(nan_blocks),
      sorted(nan_blocks)[:20],
  )

  short = {name: store[name].attrs['short_name'] for name in build.FIELDS}
  df = pd.DataFrame(means, index=times).rename(columns=short)
  os.makedirs(results_dir, exist_ok=True)
  df.to_csv(os.path.join(results_dir, 'global_means.csv'))
  with pd.option_context('display.width', 200, 'display.max_rows', 200):
    logging.info(
        'annual global means (W m**-2):\n%s',
        df.resample('YS').mean().round(2).to_string(),
    )
    for year in DEFAULT_YEARS:
      logging.info(
          'monthly global means %d:\n%s',
          year,
          df.loc[str(year)].resample('MS').mean().round(1).to_string(),
      )
    logging.info(
        'per-time global-mean range:\n%s',
        df.agg(['min', 'max']).round(1).to_string(),
    )
  return df


def check_samples(output: str, sample_times: list[str]) -> None:
  store = xarray.open_zarr(output, chunks=None)
  source = build.open_source()
  reference = build.open_reference()
  regridder = build.make_regridder(source, reference)
  regridder = type(regridder)(
      regridder.source_grid, regridder.target_grid, skipna=True
  )
  for t in sample_times:
    t = pd.Timestamp(t)
    hours = pd.date_range(
        t - pd.Timedelta(hours=build.HOURS_PER_STEP - 1), t, freq='h'
    )
    hourly = source[list(build.FIELDS)].sel(time=hours).compute()
    regridded = xarray_utils.regrid_horizontal(hourly, regridder).transpose(
        'time', 'longitude', 'latitude'
    )
    recomputed = regridded.sum('time') / build.SECONDS_PER_STEP
    stored = store[list(build.FIELDS)].sel(time=t).compute()
    ref = reference[list(build.FIELDS)].sel(time=t).compute()
    for name in build.FIELDS:
      diff = np.abs(stored[name].values - recomputed[name].values)
      hour_diff = np.abs(
          regridded[name].isel(time=-1).values - ref[name].values
      )
      logging.info(
          'sample %s %-36s 6h mean vs recomputed: max abs %.3g W m**-2'
          ' (rel %.2g); hourly vs reference: rel %.2g',
          t,
          name,
          np.nanmax(diff),
          np.nanmax(diff) / np.nanmax(np.abs(recomputed[name].values)),
          np.nanmax(hour_diff) / np.nanmax(np.abs(ref[name].values)),
      )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('--output', required=True)
  parser.add_argument('--workers', type=int, default=32)
  parser.add_argument('--sample-times', nargs='*', default=DEFAULT_SAMPLE_TIMES)
  parser.add_argument(
      '--results-dir', default=os.environ.get('RESULTS_DIR', '.')
  )
  args = parser.parse_args()
  logging.basicConfig(
      level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s'
  )
  check_samples(args.output, list(args.sample_times))
  check_completeness(args.output, args.workers, args.results_dir)


if __name__ == '__main__':
  main()
