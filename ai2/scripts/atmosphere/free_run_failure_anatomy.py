"""Where, at which level and in which variable free runs first leave ERA5's range before they go non-finite.

  python ai2/scripts/atmosphere/free_run_failure_anatomy.py OUTPUT_DIR RUN_DIR [RUN_DIR ...]
      [--climatology-years 2010-2019] [--cache-dir DIR] [--climatology PATH]

Reads each RUN_DIR's (free_run.py's OUTPUT_DIR, run with --save-state-before-failure) `summary.json` and, for each
seed that went non-finite, `seed{N}/pre_failure.nc`. Each output's fields (z, t, u, v, q on the 37 levels, t2m, 6 h
precipitation) are compared with ERA5's range at the output's calendar month, field, level and latitude row (the least
and greatest value over every longitude and every 6-hourly sample of `--climatology-years`, two 6-day blocks a
month; precipitation in log10). A point's envelope ratio is |value - centre| / half-width of that range, 1 at
ERA5's extremes. A point "exceeds" beyond its field and level's threshold: the larger of `THRESHOLD` (1.5, past
ERA5's extremes by a quarter of their range) and `CALIBRATION_MARGIN` times the largest ratio ERA5 itself reaches at
the windows' own times (held out of the climatology), so ERA5 never exceeds. Ratios are reported over the threshold.
Levels above `MIN_PRESSURE` (10 hPa) are left out: the model's observations there are off ERA5's from the first
outputs.

Per failing seed it reports which fields are non-finite at the non-finite output, and two views of the window.
Model space: the power of each modal prognostic at total wavenumbers >= `HIGH_WAVENUMBER` (42) per sigma level,
against its mean over the window's first day; the variable and level that grow most by the last finite output (the
lead), when its growth passes 2x, 10x and 100x for good, its e-folding time over the last 12 h, its growth per
level, the wavenumber its power peaks at, and where (and what is under) the largest value of its small-scale part
on the grid lies 78 to 6 h before the non-finite output, with the share of that part's variance within 10 degrees of
the equator. Observation space: the field-levels already beyond their threshold in the window's first day (standing
biases), and those that cross it later and stay beyond it to the last finite output, in order, each with the point
most beyond it then, its value against ERA5's range and what is under it.

Written to OUTPUT_DIR (local or gs://): `climatology.nc` (reused if present, else started from `--climatology`; only
the months it lacks are built), `anatomy.json` (everything above, per seed), `anatomy.md` (the table across seeds),
per seed `<run>_seed{N}_{modal_growth,modal_maps,spectra,obs}.png`, and `onsets_map.png` across seeds.
"""

import argparse
import json
import logging
import pathlib
import tempfile

from dinosaur import spherical_harmonic
from etils import epath
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top
from ngcm_tools.scoring import forecasts
import numpy as np
import pandas as pd
import xarray

PRESSURE_VARIABLES = (
    'geopotential',
    'temperature',
    'u_component_of_wind',
    'v_component_of_wind',
    'specific_humidity',
)
SURFACE_VARIABLES = ('2m_temperature', 'total_precipitation_6hr')
SHORT = {
    'geopotential': 'z',
    'temperature': 't',
    'u_component_of_wind': 'u',
    'v_component_of_wind': 'v',
    'specific_humidity': 'q',
    '2m_temperature': 't2m',
    'total_precipitation_6hr': 'tp6h',
}
SURFACE_LEVEL = (
    0  # the `pressure` label surface fields are given in the stacked arrays
)
LOGGED = ('tp6h',)
LOG_FLOOR = 1e-9
MIN_PRESSURE = 10  # hPa; the model's observations of higher levels are off ERA5's from the first outputs
THRESHOLD = 1.5  # the least threshold: an envelope ratio beyond ERA5's extremes by a quarter of their range
CALIBRATION_MARGIN = (
    1.25  # thresholds are at least this times held-out ERA5's largest ratio
)
HIGH_WAVENUMBER = 42
BLOCK_DAYS = 6
BLOCK_STARTS = (
    1,
    16,
)  # the days of each month the climatology's 6-day blocks start
GRAVITY = 9.80665
OUTPUT_HOURS = 6


def _read_bytes(path: str, cache_dir: pathlib.Path) -> pathlib.Path:
  """A local copy of `path`, local or gs://, cached in `cache_dir` by its path."""
  if not path.startswith('gs://'):
    return pathlib.Path(path)
  local = cache_dir / path.removeprefix('gs://')
  if not local.exists():
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(epath.Path(path).read_bytes())
  return local


def stack(dataset: xarray.Dataset) -> xarray.DataArray:
  """`dataset`'s fields as one array (field, pressure, ..., longitude, latitude): surface fields at
  `SURFACE_LEVEL`, NaN at the other levels, and pressure-level fields NaN at `SURFACE_LEVEL`.
  """
  dataset = dataset.assign_coords(
      pressure=dataset.pressure.values.astype(np.float64)
  )
  pressure = np.concatenate([[SURFACE_LEVEL], dataset.pressure.values])
  arrays = []
  for name in PRESSURE_VARIABLES + SURFACE_VARIABLES:
    values = dataset[name]
    if 'pressure' not in values.dims:
      values = values.expand_dims(pressure=[SURFACE_LEVEL])
    arrays.append(values.reindex(pressure=pressure))
  return xarray.concat(arrays, dim=pd.Index(list(SHORT.values()), name='field'))


def transform(values: xarray.DataArray) -> xarray.DataArray:
  """Stacked fields (`stack`) as they are compared with ERA5's envelope: precipitation as log10 of the value,
  floored at `LOG_FLOOR`; the others as they are."""
  logged = values.field.isin(list(LOGGED))
  return xarray.where(
      logged, np.log10(np.maximum(values, LOG_FLOOR)), values
  ).transpose(*values.dims)


def climatology(
    data: forecasts.Era5, months: list[int], years: list[int]
) -> xarray.Dataset:
  """Per month of `months`: ERA5's least and greatest value per field, level and latitude row over every longitude
  and every 6-hourly sample of `years`' 6-day blocks starting on `BLOCK_STARTS` of the month.
  """
  monthly = []
  for month in months:
    low, high = None, None
    for year in years:
      for day in BLOCK_STARTS:
        first = pd.Timestamp(year=year, month=month, day=day)
        times = pd.date_range(first, periods=BLOCK_DAYS * 4, freq='6h')
        block = xarray.merge([
            data.pressure[list(PRESSURE_VARIABLES)].sel(time=times),
            data.surface[['2m_temperature']].sel(time=times),
            data.precipitation[['total_precipitation_6hr']].sel(time=times),
        ]).compute()
        values = stack(block.rename(level='pressure'))
        block_low = values.min(('time', 'longitude'))
        block_high = values.max(('time', 'longitude'))
        low = block_low if low is None else np.minimum(low, block_low)
        high = block_high if high is None else np.maximum(high, block_high)
        logging.info('climatology: %d-%02d-%02d read', year, month, day)
    monthly.append(xarray.Dataset({'min': low, 'max': high}))
  return xarray.concat(monthly, pd.Index(months, name='month')).assign_attrs(
      years=f'{years[0]}-{years[-1]}',
      blocks=f'{BLOCK_DAYS}-day blocks from days {BLOCK_STARTS}',
  )


def envelope_ratio(
    window: xarray.Dataset, clim: xarray.Dataset
) -> xarray.DataArray:
  """|value - c| / h (time, field, pressure, longitude, latitude), for c and h the centre and half-width of ERA5's
  range (`climatology`) at the output's month, field, level and latitude row, both after `transform`: 1 at ERA5's
  extremes. Levels above `MIN_PRESSURE` are NaN."""
  values = transform(
      stack(window).transpose(
          'time', 'field', 'pressure', 'longitude', 'latitude'
      )
  )
  ratios = []
  for month in np.unique(window.time.dt.month.values):
    selected = values.isel(time=window.time.dt.month.values == month)
    monthly = transform(clim.sel(month=month, drop=True).to_array('stat'))
    low, high = monthly.sel(stat='min'), monthly.sel(stat='max')
    centre, half = (high + low) / 2, (high - low) / 2
    ratios.append((np.abs(selected - centre) / half).astype(np.float32))
  ratio = xarray.concat(ratios, 'time')
  keep = (ratio.pressure == SURFACE_LEVEL) | (ratio.pressure >= MIN_PRESSURE)
  return ratio.where(keep)


def _level_class(field: str, pressure: float) -> str:
  if field in ('t2m', 'tp6h'):
    return 'surface'
  if pressure <= 50:
    return 'stratosphere (<=50 hPa)'
  if pressure <= 150:
    return 'lower stratosphere/tropopause (70-150 hPa)'
  if pressure <= 400:
    return 'upper troposphere (175-400 hPa)'
  if pressure <= 700:
    return 'mid troposphere (450-700 hPa)'
  return 'lower troposphere (>=750 hPa)'


def _latitude_band(latitude: float) -> str:
  if abs(latitude) >= 60:
    return 'polar (|lat|>=60)'
  if abs(latitude) <= 23.5:
    return 'tropics'
  return 'midlatitudes'


def describe_point(
    window: xarray.Dataset,
    static: xarray.Dataset,
    sea_ice: xarray.DataArray,
    time: np.datetime64,
    field: str,
    pressure: float,
    longitude: float,
    latitude: float,
) -> dict:
  """What is under a point: land fraction, orography height, ERA5's sea ice then, its latitude band and level
  class, and whether the level is below the model's surface there."""
  point = dict(longitude=longitude, latitude=latitude)
  surface_height = float(static.geopotential_at_surface.sel(point)) / GRAVITY
  below_ground = None
  if field not in ('t2m', 'tp6h'):
    height = (
        float(window.geopotential.sel(time=time, pressure=pressure, **point))
        / GRAVITY
    )
    below_ground = bool(height < surface_height)
  return {
      'land_fraction': round(float(static.land_sea_mask.sel(point)), 2),
      'orography_m': round(surface_height),
      'era5_sea_ice': round(float(sea_ice.sel(time=time, **point)), 2),
      'latitude_band': _latitude_band(latitude),
      'level_class': _level_class(field, pressure),
      'below_model_surface': below_ground,
  }


def point_value(
    window: xarray.Dataset, clim: xarray.Dataset, time, point: dict
) -> dict:
  """The value at a point (`_argmax_point`) and ERA5's range at its month, field, level and latitude row."""
  values = stack(window).sel(
      time=time,
      field=point['field'],
      pressure=point['pressure'],
      longitude=point['longitude'],
      latitude=point['latitude'],
  )
  envelope = clim.sel(
      month=pd.Timestamp(time).month,
      field=point['field'],
      pressure=point['pressure'],
      latitude=point['latitude'],
  )
  return {
      'value': float(values),
      'era5_min': float(envelope['min']),
      'era5_max': float(envelope['max']),
  }


def era5_window(data: forecasts.Era5, times: np.ndarray) -> xarray.Dataset:
  """ERA5 at `times`, laid out as a `pre_failure.nc` window."""
  return (
      xarray.merge([
          data.pressure[list(PRESSURE_VARIABLES)].sel(time=times),
          data.surface[['2m_temperature']].sel(time=times),
          data.precipitation[['total_precipitation_6hr']].sel(time=times),
      ])
      .compute()
      .rename(level='pressure')
  )


def _argmax_point(ratio: xarray.DataArray) -> dict:
  """The field, level and point of `ratio`'s largest value (NaN ignored), and the value."""
  values = ratio.values
  index = np.unravel_index(np.nanargmax(values), values.shape)
  point = {
      dim: np.asarray(ratio[dim].values[i]).tolist()
      for dim, i in zip(ratio.dims, index)
  }
  point['ratio'] = float(values[index])
  return point


def efolding_hours(hours: np.ndarray, values: np.ndarray) -> float | None:
  """The e-folding time of `values` by a least-squares fit of its log against `hours`, or None if it does not
  grow or there are fewer than 3 values."""
  if len(values) < 3:
    return None
  slope = np.polyfit(hours, np.log(values), 1)[0]
  return float(1 / slope) if slope > 0 else None


def analyze_seed(
    label: str,
    window: xarray.Dataset,
    clim: xarray.Dataset,
    static: xarray.Dataset,
    sea_ice: xarray.DataArray,
    thresholds: xarray.DataArray,
    figures_dir: pathlib.Path,
) -> dict:
  """The anatomy of one failing seed's window (see the module docstring), with its figures written to
  `figures_dir`."""
  start = pd.Timestamp(window.attrs['start'])
  fail_hour = int(window.attrs['first_non_finite_hour'])
  failed_at = start + pd.Timedelta(hours=fail_hour)
  finite = window.isel(time=window.finite.values)
  last = window.isel(time=-1)
  hours_to_fail = lambda time: float(
      (failed_at - pd.Timestamp(time)) / pd.Timedelta(hours=1)
  )
  result = {
      'start': start.isoformat(),
      'first_non_finite': failed_at.isoformat(),
      'days_finite': (fail_hour - OUTPUT_HOURS) / 24,
      'window_days': len(window.time) / 4,
  }

  non_finite = {}
  for name in PRESSURE_VARIABLES + SURFACE_VARIABLES:
    bad = ~np.isfinite(last[name].values)
    if bad.any():
      entry = {'points': int(bad.sum())}
      if 'pressure' in last[name].dims:
        levels = last.pressure.values[bad.any(axis=(1, 2))]
        entry['levels_hpa'] = [float(levels.min()), float(levels.max())]
      non_finite[SHORT[name]] = entry
  result['non_finite_output'] = non_finite

  result['modal'] = modal_anatomy(label, finite, failed_at, static, figures_dir)

  # observation space: field-levels beyond their threshold from some output to the last finite one
  ratio = (envelope_ratio(finite, clim) / thresholds).load()
  peak = ratio.max(('longitude', 'latitude'))
  flags = (peak > 1).values  # (time, field, pressure)
  persistent = np.flip(np.cumprod(np.flip(flags, 0), 0), 0).astype(bool)
  first_day = flags[:4].any(0)
  result['obs_pre_existing'] = {
      str(field): [
          float(pressure)
          for j, pressure in enumerate(peak.pressure.values)
          if first_day[i, j]
      ]
      for i, field in enumerate(peak.field.values)
      if first_day[i].any()
  }
  new = []
  for i, field in enumerate(peak.field.values):
    for j, pressure in enumerate(peak.pressure.values):
      if first_day[i, j] or not persistent[:, i, j].any():
        continue
      time = finite.time.values[np.argmax(persistent[:, i, j])]
      point = _argmax_point(
          ratio.sel(time=time, field=field, pressure=pressure).expand_dims(
              field=[field], pressure=[pressure]
          )
      )
      point.update(
          hours_before_nan=hours_to_fail(time),
          **point_value(finite, clim, time, point),
          **describe_point(
              finite,
              static,
              sea_ice,
              time,
              point['field'],
              point['pressure'],
              point['longitude'],
              point['latitude'],
          ),
      )
      new.append(point)
  new.sort(key=lambda point: (-point['hours_before_nan'], -point['ratio']))
  result['obs_new_exceedances'] = new
  _plot_obs(label, ratio, finite, failed_at, figures_dir)
  return result


def modal_anatomy(
    label: str,
    finite: xarray.Dataset,
    failed_at: pd.Timestamp,
    static: xarray.Dataset,
    figures_dir: pathlib.Path,
) -> dict:
  """The growth, level, location and scale of the modal prognostics' small-scale power (total wavenumbers >=
  `HIGH_WAVENUMBER`) over the window, against its first day."""
  grid = spherical_harmonic.Grid.TL63(
      spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics
  )
  names = [
      name
      for name in finite.data_vars
      if name.startswith('modal_') and 'sigma' in finite[name].dims
  ]
  if not names:
    return {}
  if finite[names[0]].shape[-2:] != grid.modal_shape:
    raise ValueError(
        f'modal shape {finite[names[0]].shape[-2:]} is not {grid.modal_shape}'
    )
  hours = (
      (finite.time.values - np.datetime64(failed_at)) / np.timedelta64(1, 'h')
  ).astype(float)
  growth, power = {}, {}
  for name in names:
    values = finite[name].values.astype(np.float64)
    power[name] = (values**2).sum(-2)  # (time, sigma, l)
    high = power[name][..., HIGH_WAVENUMBER:].sum(-1)
    growth[name] = high / high[:4].mean(0)
  lead_name = max(names, key=lambda name: growth[name][-1].max())
  lead_sigma = int(growth[lead_name][-1].argmax())
  lead = growth[lead_name][:, lead_sigma]
  persistent = lambda factor: (
      float(-hours[np.argmax(np.flip(np.cumprod(np.flip(lead >= factor))))])
      if lead[-1] >= factor
      else None
  )
  result = {
      'lead': f'{lead_name.removeprefix("modal_")} sigma {lead_sigma}',
      'lead_growth_last_finite': float(lead[-1]),
      'hours_before_nan_lead_above': {
          f'{factor}x': persistent(factor) for factor in (2, 10, 100)
      },
      'efolding_hours_last_12h': efolding_hours(
          hours[-3:] - hours[-3], lead[-3:]
      ),
      'lead_growth_by_sigma_last_finite': [
          round(float(value), 1) for value in growth[lead_name][-1, :6]
      ],
      'growth_last_finite_by_variable': {
          name.removeprefix('modal_'): {
              'max': round(float(growth[name][-1].max()), 1),
              'sigma': int(growth[name][-1].argmax()),
          }
          for name in names
      },
  }
  spectrum = power[lead_name][:, lead_sigma]
  result['lead_peak_wavenumber_last_finite'] = (
      int(spectrum[-1, 1:].argmax()) + 1
  )
  l_axis = grid.modal_axes[1]
  latitude = np.rad2deg(np.arcsin(grid.nodal_axes[1]))
  longitude = np.rad2deg(grid.nodal_axes[0])
  equatorial = np.abs(latitude) <= 10
  locations, maps = [], {}
  for back in (13, 9, 5, 3, 2, 1):
    if back > len(hours):
      continue
    modal = finite[lead_name].isel(sigma=lead_sigma).values[-back]
    nodal = np.asarray(
        grid.to_nodal(np.where(l_axis[None, :] >= HIGH_WAVENUMBER, modal, 0))
    )
    i, j = np.unravel_index(np.abs(nodal).argmax(), nodal.shape)
    point = dict(longitude=float(longitude[i]), latitude=float(latitude[j]))
    locations.append({
        'hours_before_nan': -hours[-back],
        **{key: round(value, 1) for key, value in point.items()},
        'equatorial_share': round(
            float((nodal[:, equatorial] ** 2).sum() / (nodal**2).sum()), 3
        ),
        'land_fraction': round(
            float(static.land_sea_mask.sel(point, method='nearest')), 2
        ),
        'orography_m': round(
            float(static.geopotential_at_surface.sel(point, method='nearest'))
            / GRAVITY
        ),
    })
    maps[-hours[-back]] = nodal
  result['lead_small_scale_peak'] = locations
  _plot_modal(label, hours, growth, names, lead_name, lead_sigma, figures_dir)
  _plot_modal_maps(
      label,
      maps,
      longitude,
      latitude,
      lead_name,
      lead_sigma,
      static,
      figures_dir,
  )
  _plot_spectra(label, hours, spectrum, lead_name, lead_sigma, figures_dir)
  return result


def _hours_axis(times: np.ndarray, failed_at: pd.Timestamp) -> np.ndarray:
  return ((times - np.datetime64(failed_at)) / np.timedelta64(1, 'h')) / 24


def _plot_obs(label, ratio, finite, failed_at, figures_dir):
  days = _hours_axis(finite.time.values, failed_at)
  fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
  by_field = ratio.max(('pressure', 'longitude', 'latitude'))
  for field in by_field.field.values:
    axes[0].semilogy(days, by_field.sel(field=field), label=str(field))
  axes[0].axhline(1, color='k', lw=0.8, ls='--')
  axes[0].set(
      xlabel='days to first non-finite output',
      ylabel='max envelope ratio / threshold',
      title=f'{label}: per field, all levels >= {MIN_PRESSURE} hPa',
  )
  axes[0].legend(fontsize=8, loc='upper left')
  by_level = ratio.sel(field='t').max(('longitude', 'latitude'))
  levels = by_level.pressure.values[by_level.pressure.values >= MIN_PRESSURE]
  image = axes[1].pcolormesh(
      days,
      levels,
      np.log10(by_level.sel(pressure=levels).values.T),
      vmin=-1,
      vmax=1,
      cmap='RdBu_r',
      shading='nearest',
  )
  axes[1].set_yscale('log')
  axes[1].invert_yaxis()
  axes[1].set(
      xlabel='days to first non-finite output',
      ylabel='pressure (hPa)',
      title='t: log10(max ratio / threshold) by level',
  )
  fig.colorbar(image, ax=axes[1])
  fig.tight_layout()
  fig.savefig(figures_dir / f'{label}_obs.png', dpi=110)
  plt.close(fig)


def _plot_modal(
    label, hours, growth, names, lead_name, lead_sigma, figures_dir
):
  days = hours / 24
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
  for sigma in range(4):
    axes[0].semilogy(
        days, growth[lead_name][:, sigma], label=f'sigma level {sigma}'
    )
  axes[0].set(
      xlabel='days to first non-finite output',
      ylabel=f'power at l >= {HIGH_WAVENUMBER} / first day',
      title=f'{label}: {lead_name.removeprefix("modal_")}',
  )
  axes[0].legend(fontsize=8, loc='upper left')
  for name in names:
    axes[1].semilogy(
        days, growth[name][:, lead_sigma], label=name.removeprefix('modal_')
    )
  axes[1].set(
      xlabel='days to first non-finite output',
      title=f'each variable, sigma level {lead_sigma}',
  )
  axes[1].legend(fontsize=8, loc='upper left')
  image = axes[2].pcolormesh(
      days,
      np.arange(growth[lead_name].shape[1]),
      np.log10(growth[lead_name].T),
      vmin=-1,
      vmax=3,
      cmap='viridis',
      shading='nearest',
  )
  axes[2].invert_yaxis()
  axes[2].set(
      xlabel='days to first non-finite output',
      ylabel='sigma level (0 = model top)',
      title=f'{lead_name.removeprefix("modal_")}: log10 growth',
  )
  fig.colorbar(image, ax=axes[2])
  fig.tight_layout()
  fig.savefig(figures_dir / f'{label}_modal_growth.png', dpi=110)
  plt.close(fig)


def _plot_modal_maps(
    label, maps, longitude, latitude, lead_name, lead_sigma, static, figures_dir
):
  shown = [h for h in sorted(maps, reverse=True) if h in (54, 18, 12, 6)]
  fig, axes = plt.subplots(
      len(shown), 1, figsize=(9, 2.6 * len(shown)), squeeze=False
  )
  for axis, back in zip(axes[:, 0], shown):
    nodal = maps[back]
    limit = np.abs(nodal).max()
    image = axis.pcolormesh(
        longitude,
        latitude,
        nodal.T,
        vmin=-limit,
        vmax=limit,
        cmap='RdBu_r',
        shading='nearest',
    )
    axis.contour(
        static.longitude,
        static.latitude,
        static.land_sea_mask.values.T,
        levels=[0.5],
        colors='k',
        linewidths=0.5,
    )
    axis.set(ylabel='latitude', title=f'{back:g} h before NaN')
    fig.colorbar(image, ax=axis)
  axes[-1, 0].set_xlabel('longitude')
  fig.suptitle(
      f'{label}: {lead_name.removeprefix("modal_")}, sigma level {lead_sigma},'
      f' l >= {HIGH_WAVENUMBER} only'
  )
  fig.tight_layout()
  fig.savefig(figures_dir / f'{label}_modal_maps.png', dpi=110)
  plt.close(fig)


def _plot_spectra(label, hours, spectrum, lead_name, lead_sigma, figures_dir):
  fig, axis = plt.subplots(figsize=(6.5, 4.2))
  wavenumbers = np.arange(spectrum.shape[-1])
  for back in (13, 9, 5, 3, 2, 1):
    if back <= len(hours):
      axis.semilogy(
          wavenumbers[1:],
          spectrum[-back, 1:],
          label=f'{-hours[-back]:g} h before NaN',
      )
  axis.set(
      xlabel='total wavenumber l',
      ylabel='power',
      title=f'{label}: {lead_name.removeprefix("modal_")}, sigma {lead_sigma}',
  )
  axis.legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(figures_dir / f'{label}_spectra.png', dpi=110)
  plt.close(fig)


def _plot_onsets(results: dict, figures_dir: pathlib.Path, static):
  fig, axis = plt.subplots(figsize=(10, 5))
  axis.contour(
      static.longitude,
      static.latitude,
      static.land_sea_mask.values.T,
      levels=[0.5],
      colors='0.5',
      linewidths=0.7,
  )
  for index, (label, result) in enumerate(results.items()):
    color = f'C{index}'
    tag = label.replace('-start2020-07-anatomy', '').replace(
        'adam5e-4-full-', ''
    )
    peaks = result.get('modal', {}).get('lead_small_scale_peak', [])
    for peak in peaks:
      if peak['hours_before_nan'] in (18, 12, 6):
        axis.plot(
            peak['longitude'],
            peak['latitude'],
            'o',
            color=color,
            ms=4 + peak['hours_before_nan'] / 3,
            mfc='none',
        )
    final = [peak for peak in peaks if peak['hours_before_nan'] == 6]
    if final:
      axis.annotate(
          tag,
          (final[0]['longitude'], final[0]['latitude']),
          fontsize=7,
          color=color,
      )
    new = result.get('obs_new_exceedances')
    if new:
      axis.plot(
          new[0]['longitude'], new[0]['latitude'], '*', color=color, ms=10
      )
  axis.set(
      xlim=(0, 360),
      ylim=(-90, 90),
      xlabel='longitude',
      ylabel='latitude',
      title=(
          'top-level small-scale peak 18/12/6 h before NaN (o, larger ='
          ' earlier); first new obs-space exceedance (*)'
      ),
  )
  fig.tight_layout()
  fig.savefig(figures_dir / 'onsets_map.png', dpi=110)
  plt.close(fig)


def table(results: dict) -> str:
  """The markdown table across seeds."""
  rows = [
      (
          '| run/seed | days finite | lead | growth at last finite | h before'
          ' NaN above 2x / 10x / 100x | e-fold (h), last 12 h | peak l | peak'
          ' at 18 h, 6 h (lat, lon) | equatorial share 54 h, 6 h | growth by'
          ' sigma 0-3 | first new obs exceedance (h before NaN) |'
      ),
      '|---|---|---|---|---|---|---|---|---|---|---|',
  ]
  for label, result in results.items():
    modal = result.get('modal', {})
    if not modal:
      rows.append(f'| {label} | {result["days_finite"]} | no modal output |')
      continue
    above = ' / '.join(
        f'{value:g}' if value is not None else '-'
        for value in modal['hours_before_nan_lead_above'].values()
    )
    peaks = {
        peak['hours_before_nan']: peak
        for peak in modal['lead_small_scale_peak']
    }
    where = ', '.join(
        f'({peaks[h]["latitude"]:g}, {peaks[h]["longitude"]:g})'
        for h in (18, 6)
        if h in peaks
    )
    shares = ', '.join(
        f'{peaks[h]["equatorial_share"]:.2f}' for h in (54, 6) if h in peaks
    )
    sigma = ' / '.join(
        f'{v:g}' for v in modal['lead_growth_by_sigma_last_finite'][:4]
    )
    efold = modal['efolding_hours_last_12h']
    new = result.get('obs_new_exceedances')
    first_new = (
        f'{new[0]["field"]} {new[0]["pressure"]:g} hPa'
        f' ({new[0]["hours_before_nan"]:g}; {new[0]["latitude"]:.0f},'
        f' {new[0]["longitude"]:.0f})'
        if new
        else 'none'
    )
    rows.append(
        f'| {label} | {result["days_finite"]} | {modal["lead"]} |'
        f' {modal["lead_growth_last_finite"]:.0f}x | {above} |'
        f' {f"{efold:.1f}" if efold else "n/a"} |'
        f' {modal["lead_peak_wavenumber_last_finite"]} | {where} | {shares} |'
        f' {sigma} | {first_new} |'
    )
  return '\n'.join(rows) + '\n'


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('output_dir')
  parser.add_argument('run_dirs', nargs='+')
  parser.add_argument('--climatology-years', default='2010-2019')
  parser.add_argument(
      '--cache-dir', help='where gs:// inputs are copied; default a temp dir'
  )
  parser.add_argument(
      '--climatology',
      help=(
          "an earlier run's climatology.nc (local or gs://) to start from when"
          ' OUTPUT_DIR has none; months it lacks are built and added'
      ),
  )
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO)
  logging.getLogger().setLevel(
      logging.INFO
  )  # absl may have installed a handler first
  first_year, last_year = map(int, args.climatology_years.split('-'))
  years = list(range(first_year, last_year + 1))
  cache_dir = pathlib.Path(args.cache_dir or tempfile.mkdtemp())
  output_dir = args.output_dir.rstrip('/')
  figures_dir = pathlib.Path(tempfile.mkdtemp())

  windows = {}
  for run_dir in args.run_dirs:
    run_dir = run_dir.rstrip('/')
    summary = json.loads(epath.Path(f'{run_dir}/summary.json').read_text())
    for seed, outcome in summary['seeds'].items():
      if outcome['first_non_finite_hour'] is None:
        continue
      label = f'{run_dir.split("/")[-1]}_seed{seed}'
      path = f'{run_dir}/seed{seed}/pre_failure.nc'
      window = xarray.open_dataset(_read_bytes(path, cache_dir))
      windows[label] = window.assign_coords(
          pressure=window.pressure.values.astype(np.float64)
      )
  logging.info('failing seeds: %s', list(windows))

  data = forecasts.Era5()
  months = sorted(
      {int(month) for w in windows.values() for month in w.time.dt.month.values}
  )
  clim_path = f'{output_dir}/climatology.nc'
  source = clim_path if epath.Path(clim_path).exists() else args.climatology
  clim = None
  if source:
    clim = xarray.open_dataset(_read_bytes(source, cache_dir)).load()
    if clim.attrs['years'] != f'{years[0]}-{years[-1]}':
      clim = None
  missing = sorted(
      set(months) - set(clim.month.values if clim is not None else [])
  )
  if missing:
    logging.info('climatology: building months %s', missing)
    new = climatology(data, missing, years)
    clim = (
        new
        if clim is None
        else xarray.concat([clim, new], 'month')
        .sortby('month')
        .assign_attrs(clim.attrs)
    )
  if missing or source != clim_path:
    local = figures_dir / 'climatology.nc'
    clim.to_netcdf(local)
    epath.Path(clim_path).parent.mkdir(parents=True, exist_ok=True)
    epath.Path(clim_path).write_bytes(local.read_bytes())
  clim = clim.load()
  static = data.surface[['land_sea_mask', 'geopotential_at_surface']].compute()

  times = np.unique(
      np.concatenate([w.time.values[w.finite.values] for w in windows.values()])
  )
  era5_ratio = envelope_ratio(era5_window(data, times), clim)
  era5_max = era5_ratio.max(('time', 'longitude', 'latitude'))
  thresholds = np.maximum(THRESHOLD, CALIBRATION_MARGIN * era5_max)
  calibration = {
      str(field): {
          'era5_max_ratio_max_over_levels': round(
              float(era5_max.sel(field=field).max()), 3
          ),
          'threshold_range': [
              round(float(thresholds.sel(field=field).min()), 3),
              round(float(thresholds.sel(field=field).max()), 3),
          ],
      }
      for field in era5_max.field.values
  }
  logging.info('calibration: %s', calibration)

  results = {}
  for label, window in windows.items():
    sea_ice = data.surface.sea_ice_cover.sel(time=window.time).compute()
    logging.info('analyzing %s', label)
    results[label] = analyze_seed(
        label, window, clim, static, sea_ice, thresholds, figures_dir
    )
  _plot_onsets(results, figures_dir, static)

  epath.Path(output_dir).mkdir(parents=True, exist_ok=True)
  epath.Path(f'{output_dir}/anatomy.json').write_text(
      json.dumps(
          {'calibration': calibration, 'seeds': results}, indent=1, default=str
      )
  )
  epath.Path(f'{output_dir}/anatomy.md').write_text(table(results))
  for figure in figures_dir.glob('*.png'):
    epath.Path(f'{output_dir}/{figure.name}').write_bytes(figure.read_bytes())
  print(table(results))


if __name__ == '__main__':
  main()
