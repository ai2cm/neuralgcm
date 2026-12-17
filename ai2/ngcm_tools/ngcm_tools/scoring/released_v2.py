"""Google's released v2 NeuralGCM: a coupled ocean-atmosphere model on the TL127 grid, its initial conditions from
ARCO ERA5, and its 7-day forecasts.

The checkpoint (`DEFAULT_CHECKPOINT`, an Orbax directory with its fiddle config) builds a
`neuralgcm.coupled.models.OceanAtmosphere`: a hybrid atmosphere on TL127 (32 sigma levels, a 1 h model timestep,
cloud ice and liquid tracers) and a learned ocean that predicts sea surface temperature and sea ice cover daily. It
takes no forcings: its ocean runs freely from the initial conditions. `load_model` loads it as Google's forecasting
quickstart does (https://neuralgcm.readthedocs.io/en/latest/forecasting_quickstart.html), through terrax's inference
API.

It assimilates ERA5 on its own grid: `InitialConditions` regrids ARCO ERA5 (0.25 deg, hourly) conservatively to TL127,
as the quickstart does, and caches each time's regridded fields (`INITIAL_CONDITIONS_CACHE`), since a time's ARCO read
is about 1 GB. Its observation operators also give ERA5's variables on our TL63 stores' grid (`ngcm_tools.era5`), so
`observation_queries` observes it exactly as `forecasts.observation_queries` observes our checkpoints, and
`V2Forecaster` is scored against the same ERA5 as they are.
"""

from collections.abc import Callable
import concurrent.futures
import functools
import logging
import os
import tempfile

import coordax
from dinosaur import jax_numpy_utils as dinosaur_jax_numpy_utils
from etils import epath
import gcsfs
import jax
import numpy as np
from ngcm_tools import jobs
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
import pandas as pd
from terrax.core import api
from terrax.core import checkpointing
from terrax.core import coordinates
from terrax.core import interpolators
from terrax.core import xarray_utils
import xarray

DEFAULT_CHECKPOINT = 'gs://neuralgcm/models/v2.0_coupled_atm_ocean_1_4_deg'
# ERA5 on 37 pressure levels and the surface, hourly at 0.25 deg, public (Google's Analysis-Ready, Cloud-Optimized ERA5)
ARCO_ERA5 = (
    'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
)
# where `InitialConditions` keeps each time's regridded fields by default, one netCDF file per time
INITIAL_CONDITIONS_CACHE = (
    'gs://ngcm-intermediate/datasets/arco-era5-tl127-initial-conditions'
)
# the pressure-level variables the model assimilates (its 'pressure' assimilation source)
PRESSURE_INPUTS = fields.PRESSURE_VARIABLES + (
    'specific_cloud_ice_water_content',
    'specific_cloud_liquid_water_content',
)
# the ocean variables it assimilates and predicts, NaN over land
OCEAN_INPUTS = fields.OCEAN_VARIABLES
# the operator observing its ocean prognostics, on its own grid
OCEAN_OPERATOR = 'era5:ocean_surface'
# dinosaur's float32 matmul algorithm for the model's spectral transforms on GPUs, by `--v2-spectral-precision`:
# 'highest', as for Google's v1 models (`forecasts.RELEASED_FLOAT32_DOT_ALGORITHM`), which were trained on TPUs; or
# dinosaur's own GPU default
SPECTRAL_PRECISIONS = {
    'highest': jax.lax.Precision.HIGHEST,
    'dinosaur_default': dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM,
}


def model_grid() -> coordinates.LonLatGrid:
  """The model's grid, TL127 (256 x 128 Gaussian)."""
  return coordinates.LonLatGrid.TL127()


def local_checkpoint(path: str, cache_root: str | None = None) -> str:
  """A local copy of the checkpoint directory `path`, downloaded once if it is on gs:// (under `cache_root`, default
  the system's temporary directory)."""
  if not path.startswith('gs://'):
    return path
  root = cache_root or os.path.join(
      tempfile.gettempdir(), 'neuralgcm_checkpoints'
  )
  local = os.path.join(root, os.path.basename(path.rstrip('/')))
  if not os.path.exists(os.path.join(local, '_CHECKPOINT_METADATA')):
    logging.info('downloading %s to %s', path, local)
    os.makedirs(local, exist_ok=True)
    gcsfs.GCSFileSystem().get(
        path.rstrip('/') + '/', local + '/', recursive=True
    )
  return local


def load_model(
    path: str = DEFAULT_CHECKPOINT, spectral_precision: str = 'highest'
) -> api.InferenceModel:
  """The model of the checkpoint directory `path` (local or gs://), for inference.

  Sets dinosaur's float32 matmul algorithm to `SPECTRAL_PRECISIONS[spectral_precision]` for the whole process first.
  """
  dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM = SPECTRAL_PRECISIONS[
      spectral_precision
  ]
  model = checkpointing.load_model_checkpoint(local_checkpoint(path))
  return api.InferenceModel.from_model_api(model)


def _regrid(
    dataset: xarray.Dataset, regridder: interpolators.ConservativeRegridder
) -> xarray.Dataset:
  """`dataset` (with a 'time' variable along its 'timedelta') regridded by `regridder`, as the quickstart does."""
  values = xarray_utils.from_xarray(xarray_utils.ensure_timedelta_axis(dataset))
  return xarray_utils.to_xarray({
      key: value if key == 'time' else regridder(value)
      for key, value in values.items()
  })


def regrid_era5(raw: xarray.Dataset) -> xarray.Dataset:
  """ERA5 at one time on a longitude-latitude grid (ARCO's layout: 'time', 'level', 'latitude', 'longitude'),
  conservatively regridded to `model_grid`, ocean variables skipping their land NaNs; with a 'timedelta' of length 1
  and the time as its 'time' variable, laid out (..., 'longitude', 'latitude').
  """
  raw = raw.sortby('latitude')
  if 'level' in raw.dims:
    raw = raw.rename({'level': 'pressure'})
  raw = raw.transpose(..., 'longitude', 'latitude')
  grid = model_grid()
  ocean = [name for name in OCEAN_INPUTS if name in raw]
  atmosphere = [name for name in raw.data_vars if name not in ocean]
  return xarray.merge(
      [
          _regrid(raw[atmosphere], interpolators.ConservativeRegridder(grid)),
          _regrid(
              raw[ocean],
              interpolators.ConservativeRegridder(grid, skipna=True),
          ),
      ],
      compat='equals',
      join='exact',
  )


@functools.cache
def _arco_era5() -> xarray.Dataset:
  return xarray.open_zarr(
      ARCO_ERA5, chunks=None, storage_options={'token': 'anon'}
  )


def read_arco_era5(time: pd.Timestamp) -> xarray.Dataset:
  """ARCO ERA5's `PRESSURE_INPUTS` and `OCEAN_INPUTS` at `time`, in its own layout, with a 'time' of length 1.

  A time's 0.25 deg fields are about 1 GB, one chunk per variable: each variable is read in a thread of its own.
  """
  era5 = _arco_era5()
  names = list(PRESSURE_INPUTS + OCEAN_INPUTS)
  with concurrent.futures.ThreadPoolExecutor(len(names)) as pool:
    arrays = pool.map(lambda name: era5[name].sel(time=[time]).load(), names)
    return xarray.Dataset(dict(zip(names, arrays)))


class InitialConditions:
  """The ERA5 the model assimilates at a time: `read`'s ERA5 (default `read_arco_era5`) regridded to TL127
  (`regrid_era5`), cached as a netCDF file per time in `cache_dir` (local or gs://; None for no cache). The last
  time's are kept in memory, and `prefetch` reads times ahead in a background thread, in order.
  """

  def __init__(
      self,
      cache_dir: str | None = INITIAL_CONDITIONS_CACHE,
      read: Callable[[pd.Timestamp], xarray.Dataset] = read_arco_era5,
  ):
    self._cache_dir = cache_dir.rstrip('/') if cache_dir else None
    self._read = read
    self._last: tuple[pd.Timestamp, xarray.Dataset] | None = None
    self._pending: dict[pd.Timestamp, concurrent.futures.Future] = {}
    self._prefetcher = concurrent.futures.ThreadPoolExecutor(1)

  def prefetch(self, times) -> None:
    """Starts reading the initial conditions at `times`, one after another, so later calls for them wait less."""
    for time in times:
      time = pd.Timestamp(time)
      if time not in self._pending:
        self._pending[time] = self._prefetcher.submit(self._get, time)

  def _cache_path(self, time: pd.Timestamp) -> str | None:
    if self._cache_dir is None:
      return None
    return f'{self._cache_dir}/{time:%Y%m%dT%H}.nc'

  def __call__(self, time: pd.Timestamp) -> xarray.Dataset:
    """The initial conditions at `time`, with a 'timedelta' of length 1."""
    time = pd.Timestamp(time)
    if self._last is not None and self._last[0] == time:
      return self._last[1]
    pending = self._pending.pop(time, None)
    initial = pending.result() if pending is not None else self._get(time)
    self._last = (time, initial)
    return initial

  def _get(self, time: pd.Timestamp) -> xarray.Dataset:
    path = self._cache_path(time)
    if path is not None and epath.Path(path).exists():
      return jobs.read_netcdf(path)
    regridded = regrid_era5(self._read(time))
    if path is not None:
      jobs.write_netcdf(regridded, path)
      logging.info('cached the initial conditions at %s in %s', time, path)
    return regridded


def model_inputs(model: api.InferenceModel, initial: xarray.Dataset):
  """`initial` (`InitialConditions`) as the model's inputs: its pressure-level and ocean ERA5."""
  initial = initial.isel(timedelta=0)
  return xarray_utils.model_inputs_from_xarray(
      {
          'era5:pressure': initial[list(PRESSURE_INPUTS) + ['time']],
          OCEAN_OPERATOR: initial[list(OCEAN_INPUTS) + ['time']],
      },
      model,
  )


def ocean_mask(initial: xarray.Dataset) -> np.ndarray:
  """The model's ocean points, (longitude, latitude) on `model_grid`: where the initial sea surface temperature is
  finite. The model keeps its ocean prognostics NaN elsewhere."""
  return np.isfinite(
      initial[fields.SEA_SURFACE_TEMPERATURE]
      .isel(timedelta=0)
      .transpose('longitude', 'latitude')
      .values
  )


def observation_queries(
    ocean: bool = False,
) -> dict[str, dict[str, coordax.Coordinate]]:
  """`forecasts.observation_queries` (ERA5's variables on TL63; the model's operators regrid to it), and with
  `ocean` its ocean prognostics on its own grid."""
  queries = forecasts.observation_queries()
  if ocean:
    grid = model_grid()
    queries[OCEAN_OPERATOR] = {name: grid for name in OCEAN_INPUTS}
  return queries


class V2Forecaster(forecasts.Forecaster):
  """The model, assimilating ERA5 (`InitialConditions`) at the start and observed every 6 h on TL63 by
  `observation_queries`, through terrax's inference API (`terrax.core.api.forecast_steps`), as
  `forecasts.TrainingCheckpointForecaster` runs our checkpoints, but without forcings.
  """

  def __init__(
      self,
      model: api.InferenceModel,
      data: forecasts.Era5,
      initial_conditions: InitialConditions,
  ):
    self._model = model
    self._data = data
    self._initial_conditions = initial_conditions
    self._queries = observation_queries()
    substeps = np.timedelta64(6, 'h') / np.timedelta64(model.timestep)
    if substeps != int(substeps):
      raise ValueError(f'the model step {model.timestep} does not divide 6 h')

  @property
  def variables(self) -> tuple[str, ...]:
    return fields.PRESSURE_VARIABLES + fields.SURFACE_VARIABLES

  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    inputs = model_inputs(self._model, self._initial_conditions(start))
    _, trajectory = api.forecast_steps(
        self._model,
        inputs,
        self._queries,
        timedelta=np.timedelta64(6, 'h'),
        steps=len(fields.LEAD_HOURS) - 1,
        rng=jax.random.key(seed),
        prepend_init=True,
    )
    trajectory = jax.device_get(trajectory)
    forecast = xarray.merge(
        [xarray_utils.to_xarray(trajectory[key]) for key in forecasts.OPERATORS]
    )
    return forecasts.scored_layout(forecast, start, self._data)
