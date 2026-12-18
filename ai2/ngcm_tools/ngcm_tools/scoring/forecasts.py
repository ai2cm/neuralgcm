"""7-day forecasts from fixed start dates, from our training checkpoints or Google's released model, and the ERA5
they are scored against.

Each forecaster gives one 6-hourly forecast from a start date and a random seed, laid out as `fields` describes:
`TrainingCheckpointForecaster` restores a demo-config training checkpoint (ai2cm/neuralgcm_ocean_temp's
`scripts/atmosphere/run_demo_config.py`)
with its EMA weights, through terrax's model API, building the model from the config the run keeps beside its
checkpoints; `ReleasedModelForecaster` runs a checkpoint of Google's released NeuralGCM (Kochkov et al. 2024) through
neuralgcm's legacy API.
`ensemble_forecasts` runs a forecaster's members from each start date. `Era5` reads the forecasts' inputs and the
ERA5 they are compared with, from the stores the demo config trains on (`ngcm_tools.era5`).
"""

import abc
from collections.abc import Iterable, Iterator
import pickle

import coordax
from dinosaur import jax_numpy_utils as dinosaur_jax_numpy_utils
from dinosaur import xarray_utils as dinosaur_xarray_utils
from etils import epath
import jax
import neuralgcm
from ngcm_tools import era5
from ngcm_tools.scoring import fields
import numpy as np
import pandas as pd
from terrax.core import api
from terrax.core import coordinates
from terrax.core import xarray_utils
from terrax.training import checkpointing
import xarray

_SIX_HOURS = np.timedelta64(6, 'h')
_STEPS = len(fields.LEAD_HOURS) - 1
# ERA5's ocean surface, which every model takes as dynamic inputs (forcings)
SEA_SURFACE_VARIABLES = ('sea_surface_temperature', 'sea_ice_cover')

# where terrax's trainer keeps the model's config in a run's root checkpoint metadata
# (`terrax.training.checkpointing._MODEL_CONFIG_KEY`)
_MODEL_CONFIG_KEY = 'fiddle_model_config'


def eval_start_dates(count: int = 64) -> list[pd.Timestamp]:
  """The start dates checkpoints are scored from: every 11 days from 2024-01-03, alternating 00 and 12 UTC.

  2024 and 2025 are held out of training (the demo config trains on 1979-2023), and the last 7-day forecast of the
  64 ends before 2026.
  """
  base = pd.date_range('2024-01-03', '2025-12-20', freq='11D')
  if not 0 < count <= len(base):
    raise ValueError(f'count must be in [1, {len(base)}], got {count}')
  return [
      day + pd.Timedelta(hours=12 * (index % 2))
      for index, day in enumerate(base[:count])
  ]


def _window(start: pd.Timestamp) -> pd.DatetimeIndex:
  """The times of a forecast from `start`, one per lead."""
  return pd.date_range(start, periods=len(fields.LEAD_HOURS), freq='6h')


def _with_lead_hours(
    dataset: xarray.Dataset, dim: str, start: pd.Timestamp
) -> xarray.Dataset:
  """`dataset`, its `dim` (times or timedeltas from `start`) replaced by `fields.LEAD_DIM`, in hours."""
  values = dataset[dim].values
  if np.issubdtype(values.dtype, np.datetime64):
    values = values - np.datetime64(start)
  hours = (values / np.timedelta64(1, 'h')).astype(int)
  if tuple(hours) != fields.LEAD_HOURS:
    raise ValueError(
        f'expected leads {fields.LEAD_HOURS} h, got {tuple(hours)}'
    )
  return (
      dataset.drop_vars(dim)
      .rename({dim: fields.LEAD_DIM})
      .assign_coords({fields.LEAD_DIM: list(hours)})
  )


class Era5:
  """ERA5 from the demo config's stores: forecasts' inputs, and the truth they are scored against."""

  def __init__(self, stores: dict[str, str] | None = None):
    """Opens `stores` (default `era5.STORES`) lazily."""
    opened = era5.open_stores(stores)
    self.pressure = opened['pressure_era5_path']
    self.surface = opened['surface_era5_path']
    self.precipitation = opened['precip_era5_path']

  def truth(self, start: pd.Timestamp) -> xarray.Dataset:
    """The ERA5 of the scored variables over a forecast from `start`, laid out as `fields` describes."""
    window = _window(start)
    truth = xarray.merge([
        self.pressure[list(fields.PRESSURE_VARIABLES)].sel(
            time=window, level=list(fields.LEVELS)
        ),
        self.surface[[fields.TEMPERATURE_2M]].sel(time=window),
        self.precipitation[[fields.PRECIPITATION]].sel(time=window),
    ]).compute()
    return _with_lead_hours(truth, 'time', start).transpose(
        fields.LEAD_DIM, 'level', 'longitude', 'latitude'
    )

  def on_grid(self, forecast: xarray.Dataset) -> xarray.Dataset:
    """`forecast`, with ERA5's longitude and latitude coordinates, once checked to be the same grid.

    Raises:
      ValueError: `forecast` is on another grid.
    """
    for dim in ('longitude', 'latitude'):
      if not np.allclose(
          forecast[dim].values, self.pressure[dim].values, atol=1e-6
      ):
        raise ValueError(f"the forecast's {dim} is not ERA5's TL63 {dim}")
    return forecast.assign_coords(
        longitude=self.pressure.longitude, latitude=self.pressure.latitude
    )


class Forecaster(abc.ABC):
  """A model that forecasts 7 days ahead from ERA5 on a start date."""

  @property
  @abc.abstractmethod
  def variables(self) -> tuple[str, ...]:
    """The scored variables (`fields.PRESSURE_VARIABLES`, `fields.SURFACE_VARIABLES`) its forecasts hold."""

  @abc.abstractmethod
  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    """A forecast from ERA5 at `start`, one member of the ensemble that `seed` picks out.

    Returns:
      The forecast of each of `variables` at every lead of `fields.LEAD_HOURS`, laid out as `fields` describes,
      without a member dimension.
    """


def ensemble_forecasts(
    forecaster: Forecaster, starts: Iterable[pd.Timestamp], members: int
) -> Iterator[tuple[pd.Timestamp, xarray.Dataset]]:
  """Each start date and the forecaster's ensemble of `members` forecasts from it, along `fields.MEMBER_DIM`.

  Member `m` of the `i`th start date is seeded with `1000 * i + m`, as the scores of Google's released model in
  `gs://ngcm-intermediate/baseline/2026-11-30-NeuralGCM-demo-batch2/figures-vs-google-step17000/` were.
  """
  if members < 1:
    raise ValueError(f'members must be at least 1, got {members}')
  for index, start in enumerate(starts):
    ensemble = [
        forecaster.forecast(start, 1000 * index + member)
        for member in range(members)
    ]
    yield start, xarray.concat(ensemble, dim=fields.MEMBER_DIM).assign_coords(
        {fields.MEMBER_DIM: range(members)}
    )


def _without_accumulation_at_start(forecast: xarray.Dataset) -> xarray.Dataset:
  """`forecast`, NaN at lead 0 for each accumulated variable, which has no interval to accumulate over there."""
  forecast = forecast.copy()
  for variable in fields.ACCUMULATED_VARIABLES:
    if variable in forecast:
      forecast[variable] = forecast[variable].where(
          forecast[fields.LEAD_DIM] > 0
      )
  return forecast


def _require_model_config(checkpoints_dir: str) -> None:
  """Raises unless a training run's checkpoints keep the config of the model they restore into.

  terrax's trainer keeps the model's config in the root metadata of a run's checkpoints (`metadata/_ROOT_METADATA`
  in `checkpoints_dir`), which a run resumed on gs:// loses: when the trainer restarts, orbax finds the metadata
  there, so does not write it again, and then deletes `metadata/` with the folders of unfinished checkpoints, since
  it holds no `commit_success.txt`. Training never reads it again; restoring a checkpoint needs it.

  Raises:
    FileNotFoundError: the run keeps no model config.
  """
  with checkpointing.read_only_manager(checkpoints_dir) as manager:
    kept = _MODEL_CONFIG_KEY in (manager.metadata().custom_metadata or {})
  if not kept:
    raise FileNotFoundError(
        f'{checkpoints_dir} keeps no model config (its'
        ' metadata/_ROOT_METADATA is missing, as after a resume on gs://), so'
        ' its checkpoints cannot be restored'
    )


def model_from_training_checkpoint(
    checkpoints_dir: str, step: int
) -> api.Model:
  """The model at `step` of a training run, with its EMA weights, built from the config the run keeps.

  Raises:
    FileNotFoundError: the run keeps no model config (`_require_model_config`).
  """
  _require_model_config(checkpoints_dir)
  return checkpointing.model_from_training_checkpoint(
      checkpoints_dir, step=step, use_ema_params=True
  )


# the keys of the observation operators the demo config and neuralgcm.plus's demo config observe ERA5 by, and the
# variables each gives
OPERATORS = {
    'era5:pressure': fields.PRESSURE_VARIABLES,
    'era5:surface': (fields.TEMPERATURE_2M,),
    'era5:precip': (fields.PRECIPITATION,),
}


def observation_queries() -> dict[str, dict[str, coordax.Coordinate]]:
  """The queries of `OPERATORS`' variables, on ERA5's TL63 grid and, for pressure-level variables, its 37 levels."""
  grid = coordinates.LonLatGrid.TL63()
  levels = coordinates.PressureLevels.with_era5_levels()
  return {
      'era5:pressure': {
          variable: coordax.CartesianProduct([levels, grid])
          for variable in fields.PRESSURE_VARIABLES
      },
      'era5:surface': {fields.TEMPERATURE_2M: grid},
      'era5:precip': {fields.PRECIPITATION: grid},
  }


def scored_layout(
    observed: xarray.Dataset, start: pd.Timestamp, data: Era5
) -> xarray.Dataset:
  """A forecast observed by `observation_queries` along `'timedelta'`, laid out as `fields` describes.

  Raises:
    ValueError: its timedeltas are not `fields.LEAD_HOURS`, or it is not on ERA5's grid.
  """
  forecast = observed.rename({'pressure': 'level'}).sel(
      level=list(fields.LEVELS)
  )
  forecast = forecast.assign_coords(level=list(fields.LEVELS))
  forecast = _with_lead_hours(forecast, 'timedelta', start)
  forecast = forecast.transpose(
      fields.LEAD_DIM, 'level', 'longitude', 'latitude'
  )
  return _without_accumulation_at_start(data.on_grid(forecast))


class TrainingCheckpointForecaster(Forecaster):
  """A demo-config model restored from a training checkpoint, with its EMA weights.

  The model is rebuilt from the config the trainer stores beside its checkpoints and run through terrax's inference API
  (`terrax.core.api.forecast_steps`): it assimilates the pressure-level ERA5 at the start, takes ERA5's sea surface
  temperature and sea ice as dynamic inputs, and is observed every 6 h by its own ERA5 observation operators, as the
  trainer's evaluation observes it.
  """

  def __init__(
      self,
      checkpoints_dir: str,
      step: int,
      data: Era5,
  ):
    """Restores the EMA weights at `step` from `checkpoints_dir`, a training run's `checkpoints`."""
    self._data = data
    model = model_from_training_checkpoint(checkpoints_dir, step)
    self._model = api.InferenceModel.from_model_api(model)
    self._queries = observation_queries()

  @property
  def variables(self) -> tuple[str, ...]:
    return fields.PRESSURE_VARIABLES + fields.SURFACE_VARIABLES

  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    pressure = (
        self._data.pressure[list(fields.PRESSURE_VARIABLES)]
        .sel(time=[start])
        .compute()
    )
    inputs = xarray_utils.model_inputs_from_xarray(
        {'era5:pressure': pressure}, self._model
    )
    # as the trainer reads them, NaN over land: the model fills them itself
    sea_surface = (
        self._data.surface[list(SEA_SURFACE_VARIABLES)]
        .sel(time=_window(start))
        .compute()
    )
    dynamic_inputs = xarray_utils.model_dynamic_inputs_from_xarray(
        {'era5:ocean_surface': sea_surface}, self._model
    )
    _, trajectory = api.forecast_steps(
        self._model,
        inputs,
        self._queries,
        timedelta=_SIX_HOURS,
        steps=_STEPS,
        dynamic_inputs=dynamic_inputs,
        rng=jax.random.key(seed),
        prepend_init=True,
    )
    trajectory = jax.device_get(trajectory)
    forecast = xarray.merge(
        [xarray_utils.to_xarray(trajectory[key]) for key in OPERATORS]
    )
    return scored_layout(forecast, start, self._data)


# the float32 matmul algorithm of dinosaur's spectral transforms on GPUs for Google's released models. dinosaur's GPU
# default (`BF16_BF16_F32_X6`) is too coarse for them, since they were trained on TPUs: their lead-0 Z500 RMSE is about
# 166 m2 s-2 with it, against about 24 on a CPU. Set for the whole process before the model is built; our own
# checkpoints, trained on GPUs with dinosaur's default, keep it.
RELEASED_FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST


def load_released_model(checkpoint_path: str) -> neuralgcm.PressureLevelModel:
  """Google's released NeuralGCM from a checkpoint pickled as Google publishes them (gs://neuralgcm/models/).

  Sets dinosaur's float32 matmul algorithm to `RELEASED_FLOAT32_DOT_ALGORITHM` for the whole process first.
  """
  dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM = (
      RELEASED_FLOAT32_DOT_ALGORITHM
  )
  with epath.Path(checkpoint_path).open('rb') as file:
    return neuralgcm.PressureLevelModel.from_checkpoint(pickle.load(file))


def released_forcings(
    model: neuralgcm.PressureLevelModel, sea_surface: xarray.Dataset
) -> dict[str, np.ndarray]:
  """`sea_surface` (ERA5's `SEA_SURFACE_VARIABLES`) as a released model's forcings, as Google's inference demo gives
  them: land NaNs filled from the nearest sea point."""
  return model.forcings_from_xarray(
      dinosaur_xarray_utils.fill_nan_with_nearest(sea_surface.compute())
  )


class ReleasedModelForecaster(Forecaster):
  """Google's released NeuralGCM, from a checkpoint pickled as Google publishes them (gs://neuralgcm/models/).

  Run as Google's inference demo runs it: encoded from the pressure-level ERA5 at the start, with ERA5's sea surface
  temperature and sea ice as forcings, their land NaNs filled from the nearest sea point. Its precipitation is
  cumulative from the start (`precipitation_cumulative_mean`, m); the 6 h accumulation at each lead is its
  difference from the lead before.
  """

  _CUMULATIVE_PRECIPITATION = 'precipitation_cumulative_mean'

  def __init__(self, checkpoint_path: str, data: Era5):
    self._model = load_released_model(checkpoint_path)
    self._data = data

  @property
  def variables(self) -> tuple[str, ...]:
    # it predicts no 2 m temperature
    return fields.PRESSURE_VARIABLES + (fields.PRECIPITATION,)

  def _forcings(self, sea_surface: xarray.Dataset):
    return released_forcings(self._model, sea_surface)

  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    window = _window(start)
    model = self._model
    inputs = model.inputs_from_xarray(
        self._data.pressure[model.input_variables].sel(time=start).compute()
    )
    sea_surface = self._data.surface[list(SEA_SURFACE_VARIABLES)]
    state = model.encode(
        inputs,
        self._forcings(sea_surface.sel(time=start)),
        jax.random.key(seed),
    )
    _, outputs = model.unroll(
        state,
        self._forcings(sea_surface.sel(time=window)),
        steps=len(window),
        timedelta=_SIX_HOURS,
        start_with_input=True,
    )
    outputs = model.data_to_xarray(jax.device_get(outputs), times=window)
    cumulative = outputs[self._CUMULATIVE_PRECIPITATION].squeeze(
        'surface', drop=True
    )
    forecast = outputs[list(fields.PRESSURE_VARIABLES)].sel(
        level=list(fields.LEVELS)
    )
    forecast[fields.PRECIPITATION] = cumulative.diff(
        'time', label='upper'
    ).reindex(time=window)
    forecast = _with_lead_hours(forecast, 'time', start)
    forecast = forecast.transpose(
        fields.LEAD_DIM, 'level', 'longitude', 'latitude'
    )
    return _without_accumulation_at_start(self._data.on_grid(forecast))
