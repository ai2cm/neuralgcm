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
It also gives the area of the water in each cell of its mesh (`wet_areas`), by
which a loss weighs its errors.
The model checks what it hands a stepper; a stepper takes it as given.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses

import coordax as cx
from flax import nnx
from neuralgcm.ocean import coordinates
import numpy as np


@dataclasses.dataclass(frozen=True, eq=False)
class WetAreas:
  """The horizontal area (m^2) of the water in each cell of a mesh's columns.

  A cell's area is that of its column, the same on every level it holds
  water; a dry cell's, below the sea floor or on land, is zero. Compared and
  hashed by value, as coordax compares coordinates, so that two weightings of
  the same areas are equal and a jitted function holding either compiles
  once; the arrays are held in NumPy.

  Attributes:
    nodes: on (nodes, levels), the cells of the node columns, where the
      tracers and the sea-surface height are.
    elements: on (elements, levels), the cells of the element columns, where
      the velocity is.
  """

  nodes: cx.Field
  elements: cx.Field

  def __post_init__(self):
    for name, dims in (
        ('nodes', (coordinates.NODES, coordinates.LEVELS)),
        ('elements', (coordinates.ELEMENTS, coordinates.LEVELS)),
    ):
      field = getattr(self, name)
      if field.dims != dims:
        raise ValueError(f'{name} must lie on {dims}, not {field.dims}')
      # + 0.0 turns -0.0 into 0.0, which compares equal but hashes apart
      areas = np.asarray(field.data, np.float64) + 0.0
      if not (np.isfinite(areas).all() and (areas >= 0).all()):
        raise ValueError(f'the areas of the {name} must be finite and >= 0')
      object.__setattr__(
          self, name, cx.field(areas, *(field.axes[dim] for dim in dims))
      )

  def _components(self):
    return tuple(
        cx.coords.ArrayKey(np.asarray(field.data))
        for field in (self.nodes, self.elements)
    ) + (cx.get_coordinate(self.nodes), cx.get_coordinate(self.elements))

  def __eq__(self, other):
    # Equality must accept any object, as for coordax.LabeledAxis.
    return (
        isinstance(other, WetAreas)
        and self._components() == other._components()
    )

  def __hash__(self):
    return hash(self._components())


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
  def wet_areas(self) -> WetAreas:
    """The area of the water in each cell of the mesh's columns.

    On the levels of `input_coordinates`; read when a loss is built, not
    traced.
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
