"""The physics of an ocean model, as a stepper with no state of its own.

`PhysicsOceanModel` (`neuralgcm.ocean.model`) holds an ocean's state and steps
it with an `OceanStepper`. The state belongs to the stepper: a dict of labelled
fields whose names and coordinates only the stepper knows, which the model
holds as they are, so that terrax's trainer can batch them. The state carries
all the history a step reads, including whether the next step is the first
after a cold start, so an interval split in two steps as one does. A stepper
starts a state from the model's inputs (`cold_start`), steps it under a surface
forcing (`interval`), and shows it as the model's values (`prognostic_values`).
Everything crossing the interface is in SI units, with temperatures in kelvin.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping

import coordax as cx
from flax import nnx


class OceanStepper(nnx.Module, abc.ABC):
  """An ocean's physics, stepping a state it does not hold (module docstring)."""

  @property
  @abc.abstractmethod
  def dt(self) -> float:
    """The length of one step, in seconds."""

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
      forcing: each field of `forcing_coordinates`, held over every step.
      steps: the number of steps.
      tendencies: tendencies held over every step, by name, some of
        `tendency_coordinates`; None for none.

    Returns:
      The state after `steps` steps, of the same fields, coordinates and
      dtypes as `state`; stepping it on steps as one longer interval would.

    Raises:
      ValueError: `forcing` lacks a field, a tendency is of something
        `tendency_coordinates` does not name, or a field of either is on
        another coordinate (`check_interval_arguments`).
    """

  @abc.abstractmethod
  def prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    """The values `state` shows, by name, among them each input."""


def check_interval_arguments(
    stepper: OceanStepper,
    forcing: Mapping[str, cx.Field],
    tendencies: Mapping[str, cx.Field] | None,
) -> None:
  """Raises unless `interval` can take `forcing` and `tendencies`.

  Args:
    stepper: the stepper whose interval is called.
    forcing: the interval's forcing.
    tendencies: the interval's tendencies, or None.

  Raises:
    ValueError: `forcing` lacks a field the stepper takes, a tendency is of
      something the stepper holds no tendency of, or a field of either is on
      another coordinate than the stepper's.
  """
  if missing := sorted(set(stepper.forcing_coordinates) - set(forcing)):
    raise ValueError(f'the surface forcing lacks {missing}')
  tendencies = tendencies or {}
  if other := sorted(set(tendencies) - set(stepper.tendency_coordinates)):
    raise ValueError(
        f'no tendency of {other} can be held; only of'
        f' {sorted(stepper.tendency_coordinates)}'
    )
  for kind, given, expected in (
      ('surface forcing', forcing, stepper.forcing_coordinates),
      ('tendency', tendencies, stepper.tendency_coordinates),
  ):
    for name in sorted(set(given) & set(expected)):
      if cx.get_coordinate(given[name]) != expected[name]:
        raise ValueError(
            f'the {kind} of {name} is on {cx.get_coordinate(given[name])},'
            f' not {expected[name]}'
        )
