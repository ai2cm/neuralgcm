"""Scratch: free_run_failure_anatomy's model-space anatomy on the last DAYS of each pre-failure window, plus the
Adam signature (divergence, sigma 0, l >= 42) measured the same way for every seed.

  python ai2/scripts/atmosphere/free_run_failure_recent.py OUT_DIR RUN_DIR... [--days 14,2]
"""

import argparse
import importlib.util
import json
import pathlib
import tempfile

from dinosaur import spherical_harmonic
from etils import epath
from ngcm_tools.scoring import forecasts
import numpy as np
import pandas as pd
import xarray

HERE = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    'anatomy', HERE / 'free_run_failure_anatomy.py'
)
anatomy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(anatomy)


def divergence_signature(finite, failed_at):
  """Divergence at sigma 0: l >= 42 power growth over the last 24 h and 12 h, e-folding over the last 12 h, the
  spectrum's peak l at the last finite output, and where its l >= 42 part peaks with its equatorial share.
  """
  grid = spherical_harmonic.Grid.TL63(
      spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics
  )
  hours = (
      (finite.time.values - np.datetime64(failed_at)) / np.timedelta64(1, 'h')
  ).astype(float)
  values = finite['modal_divergence'].isel(sigma=0).values.astype(np.float64)
  power = (values**2).sum(-2)  # time, l
  high = power[:, anatomy.HIGH_WAVENUMBER :].sum(-1)
  l_axis = grid.modal_axes[1]
  latitude = np.rad2deg(np.arcsin(grid.nodal_axes[1]))
  longitude = np.rad2deg(grid.nodal_axes[0])
  nodal = np.asarray(
      grid.to_nodal(
          np.where(l_axis[None, :] >= anatomy.HIGH_WAVENUMBER, values[-1], 0)
      )
  )
  i, j = np.unravel_index(np.abs(nodal).argmax(), nodal.shape)
  equatorial = np.abs(latitude) <= 10
  at = lambda h: int(np.argmin(np.abs(hours + h)))
  return {
      'last_finite_hours_before_nan': float(-hours[-1]),
      'growth_last_24h': float(high[-1] / high[at(-hours[-1] + 24)]),
      'growth_last_12h': float(high[-1] / high[at(-hours[-1] + 12)]),
      'efolding_hours_last_12h': anatomy.efolding_hours(
          hours[-3:] - hours[-3], high[-3:] / high[-3]
      ),
      'peak_l_last_finite': int(power[-1, 1:].argmax()) + 1,
      'small_scale_peak': {
          'latitude': round(float(latitude[j]), 1),
          'longitude': round(float(longitude[i]), 1),
      },
      'equatorial_share': round(
          float((nodal[:, equatorial] ** 2).sum() / (nodal**2).sum()), 3
      ),
      'high_power_last_finite_over_window_first_day': float(
          high[-1] / high[:4].mean()
      ),
  }


def main():
  p = argparse.ArgumentParser()
  p.add_argument('out')
  p.add_argument('runs', nargs='+')
  p.add_argument('--days', default='14,2')
  p.add_argument('--cache-dir', default='/tmp/recent-cache')
  a = p.parse_args()
  cache = pathlib.Path(a.cache_dir)
  figures = pathlib.Path(tempfile.mkdtemp())
  data = forecasts.Era5()
  static = data.surface[['land_sea_mask', 'geopotential_at_surface']].compute()
  results = {}
  for run in a.runs:
    run = run.rstrip('/')
    summary = json.loads(epath.Path(f'{run}/summary.json').read_text())
    for seed, outcome in summary['seeds'].items():
      if outcome['first_non_finite_hour'] is None:
        continue
      label = f'{run.split("/")[-1]}_seed{seed}'
      print(label, flush=True)
      window = xarray.open_dataset(
          anatomy._read_bytes(f'{run}/seed{seed}/pre_failure.nc', cache)
      )
      start = pd.Timestamp(window.attrs['start'])
      failed_at = start + pd.Timedelta(
          hours=int(window.attrs['first_non_finite_hour'])
      )
      finite = window.isel(time=window.finite.values)
      res = {'divergence_sigma0': divergence_signature(finite, failed_at)}
      for days in map(float, a.days.split(',')):
        recent = finite.isel(time=slice(-int(days * 4), None))
        res[f'modal_last_{days:g}d'] = anatomy.modal_anatomy(
            f'{label}_last{days:g}d', recent, failed_at, static, figures
        )
      results[label] = res
  (figures / 'recent.json').write_text(
      json.dumps(results, indent=1, default=str)
  )
  dest = a.out.rstrip('/')
  epath.Path(dest).mkdir(parents=True, exist_ok=True)
  for f in figures.iterdir():
    epath.Path(f'{dest}/{f.name}').write_bytes(f.read_bytes())


if __name__ == '__main__':
  main()
