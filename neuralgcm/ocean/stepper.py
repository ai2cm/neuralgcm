"""The physics of an ocean model, as a stepper with no state of its own.

`OceanModel` (`neuralgcm.ocean.model`) holds an ocean's state and steps
it with an `OceanStepper`. The state belongs to the stepper: a dict of labelled
fields whose names and coordinates only the stepper knows, which the model
holds as they are, so that terrax's trainer can batch them. The state carries
all the history a step reads, including whether the next step is the first
after a cold start, so an interval split in two steps as one does. A stepper
starts a state from the model's inputs (`cold_start`), steps it under a surface
forcing (`interval`), and shows it as the model's values (`prognostic_values`).
Everything crossing the interface is in SI units, with temperatures in kelvin.
It also gives the area of each cell of its mesh (`cell_areas`) and which cells
hold ocean (`ocean_mask`), by which a loss weighs its errors.
The model checks what it hands a stepper; a stepper takes it as given.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping

import coordax as cx
from flax import nnx
import numpy as np


class OceanStepper(nnx.Module, abc.ABC):
  """An ocean's physics, which steps a state it does not hold.

  The module docstring describes the state and the interface.
  """

  @property
  @abc.abstractmethod
  def dt(self) -> np.timedelta64:
    """The length of one step."""

  @property
  @abc.abstractmethod
  def input_coordinates(self) -> Mapping[str, cx.Coordinate]:
    """The inputs `cold_start` takes, by name, each on its coordinate."""

  @property
  @abc.abstractmethod
  def required_inputs(self) -> frozenset[str]:
    """The inputs `cold_start` cannot do without; it defaults the others."""

  @property
  @abc.abstractmethod
  def forcing_coordinates(self) -> Mapping[str, cx.Coordinate]:
    """The surface forcing `interval` takes, by name, each on its coordinate."""

  @property
  @abc.abstractmethod
  def tendency_coordinates(self) -> Mapping[str, cx.Coordinate]:
    """What `interval` can hold a tendency of, by name, on its coordinate.

    Each is an input, whose tendency is its rate of change per second.
    """

  @property
  @abc.abstractmethod
  def cell_areas(self) -> dict[str, cx.Field]:
    """The horizontal area (m^2) of each cell of the mesh's columns.

    Under `coordinates.NODES`, the node columns' cells on (nodes, levels);
    under `coordinates.ELEMENTS`, the element columns' on (elements, levels).
    A cell's area may shrink with depth, where the sea floor cuts into it.
    Read when a loss is built, not traced.
    """

  @property
  @abc.abstractmethod
  def ocean_mask(self) -> dict[str, cx.Field]:
    """Whether each cell of the mesh's columns holds ocean, as `cell_areas`.

    False below the sea floor and on land. A column's top level is the mask
    of the surface. Read when a loss is built, not traced.
    """

  @abc.abstractmethod
  def cold_start(self, inputs: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
    """The state starting from `inputs`, with no history of earlier steps.

    The first step from it starts afresh, reading no such history.

    Args:
      inputs: each required input and any of the others, on the coordinates
        of `input_coordinates`.

    Returns:
      The state, in the stepper's own dtypes whatever those of `inputs`.
    """

  @abc.abstractmethod
  def interval(
      self,
      state: Mapping[str, cx.Field],
      forcing: Mapping[str, cx.Field],
      *,
      steps: int,
      tendencies: Mapping[str, cx.Field] | None = None,
  ) -> dict[str, cx.Field]:
    """`steps` steps from `state`, held under one record of `forcing`.

    Pure: jit-, scan- and grad-safe, with the state and tendencies traced, so
    one compiled program steps a cold start and a state already stepped.

    Args:
      state: the state to step from.
      forcing: each field of `forcing_coordinates`, on its coordinate, held
        over every step.
      steps: the number of steps.
      tendencies: tendencies held over every step, by name, some of
        `tendency_coordinates`, each on its coordinate; None for none.

    Returns:
      The state after `steps` steps, of the same fields, coordinates and
      dtypes as `state`; stepping it on steps as one longer interval would.
    """

  @abc.abstractmethod
  def prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    """The values `state` shows, by name, among them each input."""
