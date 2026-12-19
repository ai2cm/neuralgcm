"""Small grids, data and states shared by `neuralgcm.plus` tests."""

from collections.abc import Mapping

import coordax as cx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_data as model_data_lib
from terrax.atmosphere import idealized_states
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing
from terrax.core import units
import xarray

SIM_UNITS = units.get_si_units()
TRACER_NAMES = ('specific_humidity',)
_DYNAMICS_KEYS = (
    'vorticity',
    'divergence',
    'temperature',
    'log_surface_pressure',
)


def small_grids_config(separate_dycore: bool) -> grids_lib.GridsConfig:
  """TL31 model grid with 8 levels, optionally with an unaliased dycore grid.

  The dycore grid mirrors the demo configuration at lower resolution: a
  quadratic Gaussian grid truncated one wavenumber below the model grid.

  Args:
    separate_dycore: Whether the dynamical core uses its own grid.

  Returns:
    The grids configuration.
  """
  return grids_lib.GridsConfig(
      model=grids_lib.ModelGridConfig(truncation=31),
      levels=grids_lib.SigmaLevelsConfig(n_levels=8),
      dycore=grids_lib.DycoreGridConfig(truncation=30)
      if separate_dycore
      else None,
  )


def small_grids(separate_dycore: bool) -> grids_lib.ModelGrids:
  """Grids of `small_grids_config`."""
  return small_grids_config(separate_dycore).build(parallelism.Mesh())


def orography_dataset(lon_lat_grid: coordinates.LonLatGrid) -> xarray.Dataset:
  """Smooth, non-zero synthetic orography in meters on `lon_lat_grid`."""
  lon = np.deg2rad(np.asarray(lon_lat_grid.fields['longitude'].data))
  lat = np.deg2rad(np.asarray(lon_lat_grid.fields['latitude'].data))
  lon, lat = np.meshgrid(lon, lat, indexing='ij')
  values = 1500.0 * np.cos(lat) ** 2 * (1 + np.sin(2 * lon) * np.cos(3 * lat))
  orography = cx.field(values, lon_lat_grid).to_xarray()
  orography.attrs['units'] = 'meter'
  return orography.to_dataset(name='orography')


def land_sea_mask(lon_lat_grid: coordinates.LonLatGrid) -> xarray.DataArray:
  """Smooth land fraction between 0 and 1 on `lon_lat_grid`."""
  lon = np.deg2rad(np.asarray(lon_lat_grid.fields['longitude'].data))
  lat = np.deg2rad(np.asarray(lon_lat_grid.fields['latitude'].data))
  lon, lat = np.meshgrid(lon, lat, indexing='ij')
  values = 0.5 + 0.5 * np.sin(lon) * np.cos(2 * lat)
  mask = cx.field(values, lon_lat_grid).to_xarray()
  mask.attrs['units'] = 'dimensionless'
  return mask


def model_data(
    lon_lat_grid: coordinates.LonLatGrid,
    scales: Mapping[str, xarray.Dataset] | None = None,
) -> model_data_lib.ModelData:
  """Synthetic orography and land/sea mask on `lon_lat_grid`."""
  surface = orography_dataset(lon_lat_grid)
  surface['land_sea_mask'] = land_sea_mask(lon_lat_grid)
  return model_data_lib.ModelData.from_datasets(surface, scales or {})


def _jw_dynamics(grids: grids_lib.ModelGrids, **kwargs) -> dict[str, cx.Field]:
  state = idealized_states.perturbed_jw(
      grids.model,
      grids.levels,
      jax.random.key(0),
      sim_units=SIM_UNITS,
      temperature_format='absolute',
      **kwargs,
  )
  return {k: state[k] for k in _DYNAMICS_KEYS}


def initial_state(grids: grids_lib.ModelGrids) -> dict[str, cx.Field]:
  """Perturbed Jablonowski-Williamson state with humidity, on the model grid."""
  state = _jw_dynamics(grids)
  state['specific_humidity'] = 1e-5 * state['temperature']
  return state


def tendencies(grids: grids_lib.ModelGrids) -> dict[str, cx.Field]:
  """Spatially structured tendencies of every `initial_state` variable."""
  base = _jw_dynamics(grids)
  shifted = _jw_dynamics(
      grids,
      u_perturb=5.0 * typing.units.m / typing.units.s,
      lon_location=np.pi / 2,
      lat_location=-np.pi / 6,
  )
  result = {k: 1e-5 * (shifted[k] - base[k]) for k in _DYNAMICS_KEYS}
  result['specific_humidity'] = 1e-9 * base['temperature']
  return result


def pressure_level_dataset(
    lon_lat_grid: coordinates.LonLatGrid,
    pressure_levels: coordinates.PressureLevels,
    time: cx.Field,
    timedelta: coordinates.TimeDelta | None = None,
) -> dict[str, cx.Field]:
  """Smooth atmosphere on pressure levels in physical units, ERA5-like.

  Geopotential is hydrostatic for a 260 K column with 1013 hPa at zero height,
  so surface pressure derived over `orography_dataset` is well defined.

  Args:
    lon_lat_grid: Horizontal grid.
    pressure_levels: Pressure levels in hPa.
    time: Scalar time at zero timedelta.
    timedelta: Optional leading timedelta axis; values vary along it.

  Returns:
    Fields keyed by ERA5 variable name, including `time`.
  """
  lon = np.deg2rad(np.asarray(lon_lat_grid.fields['longitude'].data))
  lon = lon[None, :, None]
  lat = np.deg2rad(np.asarray(lon_lat_grid.fields['latitude'].data))
  lat = lat[None, None, :]
  p = np.asarray(pressure_levels.centers, np.float64)[:, None, None]
  ones = np.ones((p.shape[0],) + lon_lat_grid.shape)
  values = {
      'geopotential': 287.0 * 260.0 * np.log(1013.0 / p) * ones,
      'temperature': (
          (288.0 * (p / 1000.0) ** 0.19 - 30.0 * np.sin(lat) ** 2) * ones
      ),
      'u_component_of_wind': 20.0 * np.cos(lat) * (p / 1000.0) * ones,
      'v_component_of_wind': 3.0 * np.sin(2 * lon) * np.cos(lat) * ones,
      'specific_humidity': 0.01 * (p / 1000.0) ** 3 * np.cos(lat) ** 2 * ones,
  }
  volume = cx.coords.compose(pressure_levels, lon_lat_grid)
  if timedelta is None:
    fields = {
        k: cx.field(v.astype(np.float32), volume) for k, v in values.items()
    }
    return fields | {'time': time}
  hours = timedelta.deltas / np.timedelta64(1, 'h')
  shift = hours[:, None, None, None]
  fields = {
      k: cx.field(
          (v[None] * (1.0 + 1e-3 * shift)).astype(np.float32),
          cx.coords.compose(timedelta, volume),
      )
      for k, v in values.items()
  }
  # time.data is a jax_datetime Datetime, which the Field.data type omits.
  times = cx.field(
      time.data + jdt.to_timedelta(timedelta.deltas),  # pyrefly: ignore[unsupported-operation]
      timedelta,
  )
  return fields | {'time': times}
