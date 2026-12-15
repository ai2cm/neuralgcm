"""7-day forecasts from fixed start dates, from our training checkpoints or Google's released model, and the ERA5
they are scored against.

Each forecaster gives one 6-hourly forecast from a start date and a random seed, laid out as `fields` describes:
`TrainingCheckpointForecaster` restores a demo-config training checkpoint (ai2cm/neuralgcm_ocean_temp's
`scripts/atmosphere/run_demo_config.py`)
with its EMA weights, through terrax's model API, building the model from the config the run keeps beside its
checkpoints or, where the run has lost it, from a stored one (`model_config_source`) once that is checked to be the
model the run trained (`model_config_check`); `ReleasedModelForecaster` runs a checkpoint of Google's released
NeuralGCM (Kochkov et al. 2024) through neuralgcm's legacy API.
`ensemble_forecasts` runs a forecaster's members from each start date. `Era5` reads the forecasts' inputs and the
ERA5 they are compared with, from the stores the demo config trains on (`ngcm_tools.era5`).
"""

import abc
from collections.abc import Callable, Iterable, Iterator
import json
import logging
import pickle

import coordax
from dinosaur import jax_numpy_utils as dinosaur_jax_numpy_utils
from dinosaur import xarray_utils as dinosaur_xarray_utils
from etils import epath
import fiddle as fdl
from flax import nnx
import jax
import neuralgcm
from ngcm_tools import era5
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import model_config_check
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from terrax.core import api
from terrax.core import checkpointing as model_checkpointing
from terrax.core import coordinates
from terrax.core import xarray_utils
from terrax.training import checkpointing
import xarray

_SIX_HOURS = np.timedelta64(6, 'h')
_STEPS = len(fields.LEAD_HOURS) - 1
# ERA5's ocean surface, which every model takes as dynamic inputs (forcings)
SEA_SURFACE_VARIABLES = ('sea_surface_temperature', 'sea_ice_cover')

# The model config of every demo-config run (ai2cm/neuralgcm_ocean_temp's `scripts/atmosphere/run_demo_config.py`): the serialized
# fiddle config of `neuralgcm.training.ngcm_2_0.demo_hybrid_atmosphere_config.get_config`'s model at the neuralgcm
# commit that repository's environment/deps.txt pins, as terrax keeps it in a run's root checkpoint metadata, copied from
# gs://ngcm-intermediate/baseline/2026-11-30-NeuralGCM-demo-batch2/demo-batch2-seed42/checkpoints/metadata/_ROOT_METADATA
# (`custom_metadata['fiddle_model_config']`), stored here without indentation. Every run's copy under gs://ngcm-intermediate/baseline/ held the same
# bytes on 2026-12-08, the Adam and Muon runs' alike: the optimizer is not part of the model's config.
DEMO_MODEL_CONFIG = epath.Path(__file__).with_name('demo_model_config.json')
# `model_config_source`'s names for the config a run keeps and for `DEMO_MODEL_CONFIG`
CHECKPOINT_MODEL_CONFIG = 'checkpoint'
STORED_DEMO_MODEL_CONFIG = 'stored_demo'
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


def model_config_source(
    checkpoints_dir: str, model_config: str | None = None
) -> str:
  """Where the config of the model a training run's checkpoints are restored into comes from.

  terrax's trainer keeps the model's config in the root metadata of a run's checkpoints (`metadata/_ROOT_METADATA`
  in `checkpoints_dir`), which a run resumed on gs:// loses: when the trainer restarts, orbax finds the metadata
  there, so does not write it again, and then deletes `metadata/` with the folders of unfinished checkpoints, since
  it holds no `commit_success.txt`. Training never reads it again; restoring a checkpoint needs it.

  Args:
    checkpoints_dir: a training run's `checkpoints`.
    model_config: a JSON file of a model's serialized fiddle config, as terrax keeps it in a run's root metadata
      (`custom_metadata['fiddle_model_config']`), to use if the run has lost its own.

  Returns:
    `CHECKPOINT_MODEL_CONFIG` if the run keeps its config. Otherwise, with a warning, `model_config` if given, else
    `STORED_DEMO_MODEL_CONFIG` (`DEMO_MODEL_CONFIG`).

  Raises:
    FileNotFoundError: `model_config` does not exist.
  """
  if model_config is not None and not epath.Path(model_config).exists():
    raise FileNotFoundError(f'no model config at {model_config}')
  with checkpointing.read_only_manager(checkpoints_dir) as manager:
    kept = _MODEL_CONFIG_KEY in (manager.metadata().custom_metadata or {})
  if kept:
    if model_config is not None:
      logging.warning(
          '%s keeps its model config: restoring into it, not into %s',
          checkpoints_dir,
          model_config,
      )
    return CHECKPOINT_MODEL_CONFIG
  source = model_config or STORED_DEMO_MODEL_CONFIG
  logging.warning(
      '%s keeps no model config (its metadata/_ROOT_METADATA is missing):'
      ' restoring into %s',
      checkpoints_dir,
      model_config or f'the stored demo config, {DEMO_MODEL_CONFIG}',
  )
  return source


def _restore_ema_params(
    model: api.Model, checkpoints_dir: str, step: int
) -> api.Model:
  """`model`, its parameters set to the EMA weights at `step` and its other saved variables restored.

  Restores as `terrax.training.checkpointing.model_from_training_checkpoint` does into the model it builds from the
  run's own config, which it cannot be given. orbax raises if the checkpoint's parameters do not have the tree
  structure and shapes of `model`'s.
  """
  state = model_checkpointing.split_model_state_for_saving(model)
  items = {'ema_params': ocp.args.StandardRestore(state.params)}
  has_non_params = bool(jax.tree.leaves(state.non_params))
  if has_non_params:
    items['non_params'] = ocp.args.StandardRestore(state.non_params)
  with checkpointing.read_only_manager(checkpoints_dir) as manager:
    restored = manager.restore(step, args=ocp.args.Composite(**items))
  nnx.update(model, restored['ema_params'])
  if has_non_params:
    nnx.update(model, restored['non_params'])
  return model


# a check of a fallback model config before a checkpoint is restored into it: given the config, it returns the outcome
# to record, or raises to refuse it (`model_config_check.FallbackCheck`)
FallbackCheck = Callable[[fdl.Buildable], str]


def model_from_training_checkpoint(
    checkpoints_dir: str,
    step: int,
    check_fallback: FallbackCheck,
    model_config: str | None = None,
) -> tuple[api.Model, str, str]:
  """The model at `step` of a training run, with its EMA weights, where its config came from, and how it was checked.

  The model is built from the config `model_config_source` picks (given `model_config`). A config whose parameters
  differ from the checkpoint's in tree structure or shape is refused; one that differs only in settings that hold no
  parameters (a time step, a filter's strength) would restore without error, so a fallback config is first given to
  `check_fallback`, which refuses it by raising.

  Returns:
    The model; the config's source (`model_config_source`); and `model_config_check.NOT_NEEDED` if the run kept its
    own config, else what `check_fallback` returned.

  Raises:
    ValueError: the checkpoint's parameters do not fit the model that config builds.
  """
  source = model_config_source(checkpoints_dir, model_config)
  if source == CHECKPOINT_MODEL_CONFIG:
    model = checkpointing.model_from_training_checkpoint(
        checkpoints_dir, step=step, use_ema_params=True
    )
    return model, source, model_config_check.NOT_NEEDED
  path = (
      DEMO_MODEL_CONFIG
      if source == STORED_DEMO_MODEL_CONFIG
      else epath.Path(source)
  )
  config = checkpointing.load_fiddle_json(path.read_text())
  check = check_fallback(config)
  model = api.Model.from_fiddle_config(config)
  return _restore_ema_params(model, checkpoints_dir, step), source, check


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

  The model is rebuilt from the config the trainer stores beside its checkpoints, or the one `model_config_source`
  falls back to where the run has lost it once `check_fallback` passes it, and run through terrax's inference API
  (`terrax.core.api.forecast_steps`): it assimilates the pressure-level ERA5 at the start, takes ERA5's sea surface
  temperature and sea ice as dynamic inputs, and is observed every 6 h by its own ERA5 observation operators, as the
  trainer's evaluation observes it.
  """

  def __init__(
      self,
      checkpoints_dir: str,
      step: int,
      data: Era5,
      check_fallback: FallbackCheck,
      model_config: str | None = None,
  ):
    """Restores the EMA weights at `step` from `checkpoints_dir`, a training run's `checkpoints`.

    `model_config` is the config to build the model from if the run has lost its own, once `check_fallback` passes
    it (`model_from_training_checkpoint`). The attributes `model_config_source` and `model_config_check` name the
    config the model was built from and the outcome of its check.
    """
    self._data = data
    model, self.model_config_source, self.model_config_check = (
        model_from_training_checkpoint(
            checkpoints_dir, step, check_fallback, model_config
        )
    )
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
