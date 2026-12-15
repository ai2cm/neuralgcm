"""Drift in a free run's pre-failure window: which levels and scales carry it.

  python ai2/scripts/atmosphere/free_run_failure_drift.py OUT_DIR RUN_DIR... [--cache-dir DIR]

Per failing seed (pre_failure.nc):
- modal power per variable and sigma level in total-wavenumber bands, against the window's first day;
- global-mean and equatorial (|lat|<=10) temperature minus ERA5 at selected pressure levels and T2m, at the same
  times; and the vertical profile of global-mean T bias at several lead times.
Writes drift.json and per seed <label>_drift.png.
"""

import argparse
import json
import pathlib
import sys
import tempfile

from etils import epath
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ngcm_tools.scoring import forecasts
import numpy as np
import pandas as pd
import xarray

BANDS = {'l0': (0, 1), 'l1-10': (1, 11), 'l11-41': (11, 42), 'l42+': (42, 1000)}
LEVELS = (10, 30, 50, 100, 200, 500, 850, 1000)
LEADS_H = (24 * 28, 24 * 21, 24 * 14, 24 * 7, 24 * 3, 24, 6)
SIGMAS = (0, 1, 2, 4, 8, 16, 24, 31)


def read(path, cache):
  if not path.startswith('gs://'):
    return pathlib.Path(path)
  local = cache / path.removeprefix('gs://')
  if not local.exists():
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(epath.Path(path).read_bytes())
  return local


def wmean(x, lat):
  w = np.cos(np.deg2rad(lat))
  return (x * w).sum(('latitude', 'longitude')) / (
      w.sum() * x.sizes['longitude']
  )


def nearest(hours, h):
  i = int(np.argmin(np.abs(hours + h)))
  return i if abs(hours[i] + h) <= 6 else None


def main():
  p = argparse.ArgumentParser()
  p.add_argument('out')
  p.add_argument('runs', nargs='+')
  p.add_argument('--cache-dir', default='/tmp/drift-cache')
  a = p.parse_args()
  cache = pathlib.Path(a.cache_dir)
  dest = a.out.rstrip('/')
  out = pathlib.Path(tempfile.mkdtemp())
  data = forecasts.Era5()
  results = {}
  for run in a.runs:
    run = run.rstrip('/')
    summary = json.loads(epath.Path(f'{run}/summary.json').read_text())
    for seed, outcome in summary['seeds'].items():
      if outcome['first_non_finite_hour'] is None:
        continue
      label = f'{run.split("/")[-1]}_seed{seed}'
      print(label, file=sys.stderr, flush=True)
      w = xarray.open_dataset(read(f'{run}/seed{seed}/pre_failure.nc', cache))
      fin = w.isel(time=np.flatnonzero(w.finite.values))
      failed_at = (
          w.time.values[~w.finite.values][0]
          if (~w.finite.values).any()
          else w.time.values[-1] + np.timedelta64(6, 'h')
      )
      hours = ((fin.time.values - failed_at) / np.timedelta64(1, 'h')).astype(
          float
      )
      res = {
          'window_days': float((hours[-1] - hours[0]) / 24),
          'first_hours_before_nan': -hours[0],
      }
      # modal band power
      names = [
          n
          for n in fin.data_vars
          if n.startswith('modal_') and 'sigma' in fin[n].dims
      ]
      band = {}
      for n in names:
        v = fin[n].values.astype(np.float64)
        pw = (v**2).sum(-2)  # time, sigma, l
        for b, (lo, hi) in BANDS.items():
          s = pw[..., lo:hi].sum(-1)
          band[(n, b)] = s / s[:4].mean(0)
      res['modal_band_growth'] = {
          f'{n.removeprefix("modal_")}|{b}': {
              f'-{h // 24}d'
              if h >= 24
              else f'-{h}h': (
                  [round(float(g[i, k]), 2) for k in SIGMAS]
                  if (i := nearest(hours, h)) is not None
                  else None
              )
              for h in LEADS_H
          }
          for (n, b), g in band.items()
      }
      res['sigmas'] = list(SIGMAS)
      # T bias vs ERA5
      times = fin.time.values
      era = (
          data.pressure[['temperature']]
          .sel(time=times, level=list(LEVELS))
          .compute()
          .rename(level='pressure')
      )
      era2 = data.surface[['2m_temperature']].sel(time=times).compute()
      lat = fin.latitude
      mt = fin.temperature.sel(pressure=list(LEVELS), method='nearest')
      et = era.temperature.transpose(*mt.dims).values
      diff = mt.copy(data=mt.values - et)
      d2 = (
          fin['2m_temperature']
          - era2['2m_temperature'].transpose(*fin['2m_temperature'].dims).values
      )
      glob = wmean(diff, lat.values)
      eq = diff.where(np.abs(lat) <= 10).mean(('longitude', 'latitude'))
      g2 = wmean(d2, lat.values)
      res['t_bias_global'] = {
          f'{int(pl)}': [
              round(float(x), 2) for x in glob.sel(pressure=pl).values[::4]
          ]
          for pl in glob.pressure.values
      }
      res['t_bias_equatorial'] = {
          f'{int(pl)}': [
              round(float(x), 2) for x in eq.sel(pressure=pl).values[::4]
          ]
          for pl in eq.pressure.values
      }
      res['t2m_bias_global'] = [round(float(x), 2) for x in g2.values[::4]]
      res['daily_hours'] = [float(x) for x in hours[::4]]
      # full profile at leads
      full = fin.temperature
      prof = {}
      for h in LEADS_H:
        i = nearest(hours, h)
        if i is None:
          continue
        e = (
            data.pressure['temperature']
            .sel(time=times[i])
            .compute()
            .rename(level='pressure')
        )
        d = full.isel(time=i) - e.transpose(*full.isel(time=i).dims).values
        prof[f'-{h}h'] = {
            int(pl): round(float(x), 2)
            for pl, x in zip(full.pressure.values, wmean(d, lat.values).values)
        }
      res['t_bias_profile_global'] = prof
      results[label] = res
      # figure
      fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), constrained_layout=True)
      for pl in glob.pressure.values:
        gs, es = glob.sel(pressure=pl).values, eq.sel(pressure=pl).values
        ax[0, 0].plot(hours / 24, gs - gs[:4].mean(), label=f'{int(pl)} hPa')
        ax[0, 1].plot(hours / 24, es - es[:4].mean(), label=f'{int(pl)} hPa')
      ax[0, 0].plot(hours / 24, g2 - g2[:4].mean(), 'k--', label='T2m')
      ax[0, 0].set_title('global-mean (T - ERA5) change since first day (K)')
      ax[0, 1].set_title(
          'equatorial (|lat|<=10) (T - ERA5) change since first day (K)'
      )
      ax[0, 0].legend(
          fontsize=7, loc='upper left', bbox_to_anchor=(0, -0.12), ncol=5
      )
      first = next(iter(prof.values()))
      res['t_bias_profile_change_global'] = {}
      for key, prow in prof.items():
        ps = np.array([q for q in prow if q >= 10])
        dv = np.array([prow[q] - first[q] for q in ps])
        res['t_bias_profile_change_global'][key] = dict(
            zip(map(int, ps), map(lambda x: round(float(x), 2), dv))
        )
        ax[0, 2].plot(dv, ps, label=key)
      ax[0, 2].set_yscale('log')
      ax[0, 2].invert_yaxis()
      ax[0, 2].set_title(
          f'global-mean (T - ERA5) change since {next(iter(prof))} (K),'
          ' p>=10 hPa'
      )
      ax[0, 2].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5))
      lead = 'modal_divergence' if 'modal_divergence' in names else names[0]
      tvar = next((n for n in names if 'temperature' in n), names[0])
      for k, (n, title) in enumerate(
          [(lead, 'divergence'), (tvar, tvar.removeprefix('modal_'))]
      ):
        for b in BANDS:
          for s, ls in ((0, '-'), (8, ':'), (24, '--')):
            ax[1, k].plot(
                hours / 24, band[(n, b)][:, s], ls, label=f'{b} sigma {s}'
            )
        ax[1, k].set_yscale('log')
        ax[1, k].set_title(f'{title} band power / first day')
      ax[1, 0].legend(
          fontsize=6, ncol=2, loc='upper left', bbox_to_anchor=(0, -0.12)
      )
      g = band[(lead, 'l42+')]
      im = ax[1, 2].pcolormesh(
          hours / 24,
          np.arange(g.shape[1]),
          np.log10(g.T),
          cmap='magma',
          shading='nearest',
      )
      ax[1, 2].invert_yaxis()
      ax[1, 2].set_title('log10 divergence l>=42 power / first day')
      ax[1, 2].set_ylabel('sigma level')
      fig.colorbar(im, ax=ax[1, 2])
      for x in ax.flat:
        if x is not ax[0, 2]:
          x.set_xlabel('days before NaN')
      fig.suptitle(label)
      fig.savefig(out / f'{label}_drift.png', dpi=110)
      plt.close(fig)
  (out / 'drift.json').write_text(json.dumps(results, indent=1))
  epath.Path(dest).mkdir(parents=True, exist_ok=True)
  for f in out.iterdir():
    epath.Path(f'{dest}/{f.name}').write_bytes(f.read_bytes())


if __name__ == '__main__':
  main()
