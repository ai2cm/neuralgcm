"""Small grids, data and states shared by `neuralgcm.plus` tests."""

import coordax as cx
import jax
import numpy as np
from neuralgcm.plus import grids as grids_lib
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
      truncation=31,
      levels=grids_lib.SigmaLevelsConfig(n_levels=8),
      dycore=grids_lib.DycoreGridConfig(
          longitude_nodes=96, latitude_nodes=48, longitude_wavenumbers=31
      )
      if separate_dycore
      else None,
  )


def small_grids(separate_dycore: bool) -> grids_lib.ModelGrids:
  """Grids of `small_grids_config`."""
  return small_grids_config(separate_dycore).build(parallelism.Mesh())


def orography_dataset(lon_lat_grid: coordinates.LonLatGrid) -> xarray.Dataset:
  """Smooth, non-zero synthetic orography in meters on `lon_lat_grid`."""
  lon = np.deg2rad(lon_lat_grid.fields['longitude'].data)
  lat = np.deg2rad(lon_lat_grid.fields['latitude'].data)
  lon, lat = np.meshgrid(lon, lat, indexing='ij')
  values = 1500.0 * np.cos(lat) ** 2 * (1 + np.sin(2 * lon) * np.cos(3 * lat))
  orography = cx.field(values, lon_lat_grid).to_xarray()
  orography.attrs['units'] = 'meter'
  return orography.to_dataset(name='orography')


def _jw_dynamics(
    grids: grids_lib.ModelGrids, **kwargs
) -> dict[str, cx.Field]:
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
