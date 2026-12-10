"""Synthetic forecasts with a known error, for the scoring tests.

`truth` is random ERA5-like data laid out as `fields` describes, on a small grid. `ensemble` adds to it, at lead
`h`, the error `(1 + h / 24) * BIAS + member_sign * SPREAD`, where `BIAS = OFFSET + AMPLITUDE * sin(longitude)` is
the same for every variable and the members' signs alternate. Every score follows in closed form:

  member RMSE          (1 + h / 24) ** 2 * (OFFSET ** 2 + AMPLITUDE ** 2 / 2) + SPREAD ** 2, square-rooted
  ensemble-mean RMSE   (1 + h / 24) * sqrt(OFFSET ** 2 + AMPLITUDE ** 2 / 2)
  CRPS (two members)   (1 + h / 24) * OFFSET - SPREAD, while BIAS > SPREAD everywhere
  global-mean bias     (1 + h / 24) * OFFSET (two members' spreads cancel)
  bias map             (1 + h / 24) * BIAS

since sin(longitude) averages 0, and its square 1/2, over the grid's longitudes, and the area weights average 1.

For the check of a fallback model config, `trainer_fiddle_config` prints a model's config inside a trainer's, as a
training run saves it on wandb, and `wandb_api` stands in for `wandb.Api`, giving that file.
"""

import dataclasses
import pathlib
from typing import Any
from unittest import mock

import fiddle as fdl
from fiddle import printing
import numpy as np
import pandas as pd
import xarray

from ai2_neuralgcm import tracking
from ai2_neuralgcm.scoring import fields

LONGITUDES = np.arange(0.0, 360.0, 45.0)
LATITUDES = np.array([-60.0, -20.0, 20.0, 60.0])
OFFSET = 3.0
AMPLITUDE = 1.0
SPREAD = 0.5
START = pd.Timestamp('2024-01-03T00')
# the environment the tests run wandb in
WANDB_OFFLINE = {'WANDB_MODE': 'offline', 'WANDB_SILENT': 'true'}


def lead_factor() -> xarray.DataArray:
  """The error's growth with lead, 1 + h / 24."""
  leads = np.array(fields.LEAD_HOURS)
  return xarray.DataArray(
      1 + leads / 24, dims=[fields.LEAD_DIM], coords={fields.LEAD_DIM: leads}
  )


def bias() -> xarray.DataArray:
  """`BIAS`, on the grid."""
  pattern = OFFSET + AMPLITUDE * np.sin(np.deg2rad(LONGITUDES))[
      :, None
  ] * np.ones(len(LATITUDES))
  return xarray.DataArray(
      pattern,
      dims=['longitude', 'latitude'],
      coords={'longitude': LONGITUDES, 'latitude': LATITUDES},
  )


def truth(seed: int) -> xarray.Dataset:
  """Random ERA5-like values of every scored variable, laid out as `fields` describes."""
  random = np.random.default_rng(seed)
  coords = {
      fields.LEAD_DIM: list(fields.LEAD_HOURS),
      'level': list(fields.LEVELS),
      'longitude': LONGITUDES,
      'latitude': LATITUDES,
  }
  pressure_dims = (fields.LEAD_DIM, 'level', 'longitude', 'latitude')
  surface_dims = (fields.LEAD_DIM, 'longitude', 'latitude')
  data = {}
  for variable in fields.PRESSURE_VARIABLES:
    data[variable] = (
        pressure_dims,
        random.normal(size=[len(coords[dim]) for dim in pressure_dims]),
    )
  for variable in fields.SURFACE_VARIABLES:
    data[variable] = (
        surface_dims,
        random.normal(size=[len(coords[dim]) for dim in surface_dims]),
    )
  return xarray.Dataset(data, coords=coords)


def ensemble(target: xarray.Dataset, members: int = 2) -> xarray.Dataset:
  """`members` forecasts of `target` with the module's error, along `fields.MEMBER_DIM`; accumulations NaN at lead 0."""
  signs = xarray.DataArray(
      [(-1.0) ** member for member in range(members)],
      dims=[fields.MEMBER_DIM],
      coords={fields.MEMBER_DIM: range(members)},
  )
  error = lead_factor() * bias() + signs * SPREAD
  forecast = target + error
  for variable in fields.ACCUMULATED_VARIABLES:
    forecast[variable] = forecast[variable].where(forecast[fields.LEAD_DIM] > 0)
  return forecast


def expected_rmse() -> xarray.DataArray:
  return np.sqrt(
      lead_factor() ** 2 * (OFFSET**2 + AMPLITUDE**2 / 2) + SPREAD**2
  )


def expected_ensemble_mean_rmse() -> xarray.DataArray:
  return lead_factor() * np.sqrt(OFFSET**2 + AMPLITUDE**2 / 2)


def expected_crps() -> xarray.DataArray:
  return lead_factor() * OFFSET - SPREAD


def expected_global_mean_bias() -> xarray.DataArray:
  return lead_factor() * OFFSET


@dataclasses.dataclass
class _Trainer:
  """A trainer's config's shape, as `ai2_neuralgcm.tracking` saves it: settings before and after the model."""

  experiment_dir: str
  model: Any
  num_steps: int


def trainer_fiddle_config(model_config: fdl.Buildable) -> str:
  """The fiddle config a training run of `model_config` saves on wandb (`tracking.FIDDLE_CONFIG_FILE`)."""
  trainer = fdl.Config(
      _Trainer,
      experiment_dir='gs://bucket/run',
      model=model_config,
      num_steps=25000,
  )
  return printing.as_str_flattened(trainer)


def wandb_api(trainer_fiddle_config_text: str) -> mock.Mock:
  """A stand-in for `wandb.Api` whose every run's `tracking.FIDDLE_CONFIG_FILE` holds `trainer_fiddle_config_text`."""

  def download(root: str, replace: bool = False) -> None:
    del replace  # unused
    pathlib.Path(root, tracking.FIDDLE_CONFIG_FILE).write_text(
        trainer_fiddle_config_text
    )

  def file(name: str) -> mock.Mock:
    if name != tracking.FIDDLE_CONFIG_FILE:
      raise ValueError(f'the run has no file {name}')
    return mock.Mock(download=mock.Mock(side_effect=download))

  api = mock.Mock()
  api.return_value.run.return_value.file.side_effect = file
  return api
