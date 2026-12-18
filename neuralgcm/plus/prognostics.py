"""The prognostic state of the atmosphere: its variables and coordinates.

Prognostics are the fields the model steps forward: divergence, vorticity,
temperature and tracers on model levels and the log of surface pressure, all
as spherical harmonic coefficients in simulation units, plus `time`. They
are a snapshot of the atmosphere at `time`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import coordax as cx
import jax_datetime as jdt
from neuralgcm.plus import grids as grids_lib
from terrax.core import pytree_utils

State = dict[str, cx.Field]
SURFACE_PRESSURE = 'log_surface_pressure'


def volume_variables(tracers: Sequence[str]) -> tuple[str, ...]:
  """Prognostic variables on model levels."""
  return ('divergence', 'vorticity', 'temperature', *tracers)


def coords(
    grids: grids_lib.ModelGrids, tracers: Sequence[str]
) -> dict[str, cx.Coordinate]:
  """Coordinates of every prognostic other than `time`."""
  ylm_grid = grids.model.ylm_grid
  volume = cx.coords.compose(grids.levels, ylm_grid)
  return {SURFACE_PRESSURE: ylm_grid} | {
      k: volume for k in volume_variables(tracers)
  }


def state_shapes(
    grids: grids_lib.ModelGrids, tracers: Sequence[str]
) -> dict[str, cx.Field]:
  """Shapes of the prognostics, including `time`, that components read."""
  prognostic_coords = coords(grids, tracers)
  time = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
  # Components build networks from these shapes, so their order is that of
  # the network inputs.
  names = (*volume_variables(tracers), SURFACE_PRESSURE)
  return {k: cx.shape_struct_field(prognostic_coords[k]) for k in names} | {
      'time': pytree_utils.shape_structure(time)
  }


def check_coordinates(
    fields: State, expected: Mapping[str, cx.Coordinate], description: str
):
  """Raises if `fields` differ from `expected` coordinates of common keys."""
  for k, v in fields.items():
    if k in expected and v.coordinate != expected[k]:
      raise ValueError(
          f'{description} {k!r} has coordinate {v.coordinate}, '
          f'expected {expected[k]}.'
      )
