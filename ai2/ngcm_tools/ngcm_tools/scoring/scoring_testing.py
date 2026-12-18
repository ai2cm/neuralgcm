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
"""

import numpy as np
import pandas as pd
import xarray

from ngcm_tools.scoring import fields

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
