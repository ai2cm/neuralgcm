"""Forcings: time-varying data the model reads but does not predict.

Forcings, such as sea surface temperature, are given to the model as datasets
with a `time` axis (terrax's dynamic inputs). A component declares the
variables it reads as `ForcingRead`s, and whoever calls it slices them at the
time of the component's inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import dataclasses

import coordax as cx
from neuralgcm.plus.terrax_pending import dynamic_io as pending_dynamic_io
from terrax.core import data_specs

# Datasets of forcings (terrax's dynamic inputs) by key, each with `time`.
Forcings = dict[str, dict[str, cx.Field]]
# Forcing variables at one time, by dataset key and then variable name.
ForcingValues = dict[str, dict[str, cx.Field]]


@dataclasses.dataclass(frozen=True)
class ForcingRead:
  """Variables of a forcing dataset read at the time of a component's inputs.

  Attributes:
    dataset: Key of the forcing dataset.
    coords: Coordinates of the variables read, by name, without the
      `timedelta` axis of the dataset.
  """

  dataset: str
  coords: Mapping[str, cx.Coordinate]


def _coords_by_dataset(
    reads: Iterable[ForcingRead],
) -> dict[str, dict[str, cx.Coordinate]]:
  """Returns the coordinates of the variables read from each dataset."""
  merged: dict[str, dict[str, cx.Coordinate]] = {}
  for read in reads:
    coords = merged.setdefault(read.dataset, {})
    for name, coord in read.coords.items():
      if coords.setdefault(name, coord) != coord:
        raise ValueError(
            f'Forcing {name!r} of {read.dataset!r} is read on {coord} and on'
            f' {coords[name]}.'
        )
  return merged


def sliced_forcings(
    reads: Iterable[ForcingRead], forcings: Forcings, time: cx.Field
) -> ForcingValues:
  """Returns the variables of `reads` at `time`.

  Args:
    reads: The variables to slice.
    forcings: Forcing datasets by key.
    time: The time to slice at.

  Returns:
    Each variable at the most recent time of its dataset that is not after
    `time`, by dataset key and then variable name.
  """
  return {
      dataset: pending_dynamic_io.sliced_dynamic_inputs(
          forcings, dataset, coords, time
      )
      for dataset, coords in _coords_by_dataset(reads).items()
  }


def forcings_spec(
    reads: Iterable[ForcingRead],
) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
  """Returns the specification of the forcings that `reads` slice."""
  spec = {}
  for dataset, coords in _coords_by_dataset(reads).items():
    spec |= pending_dynamic_io.dynamic_inputs_spec(dataset, coords)
  return spec


def forcing_shapes(reads: Iterable[ForcingRead]) -> ForcingValues:
  """Returns shapes of the variables of `reads` at one time."""
  return {
      dataset: {k: cx.shape_struct_field(c) for k, c in coords.items()}
      for dataset, coords in _coords_by_dataset(reads).items()
  }
