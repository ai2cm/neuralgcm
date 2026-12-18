"""Random fields: the model's source of stochasticity.

A model declares its random fields once, by name, and each learned component
lists the names of those it reads, as features. A random field is a Gaussian
process in space and time. It has a *state* and a *sample*: the values of
that state on the model grid, which is what components read. Every field is
sampled when a forecast starts. The state of a field that the atmosphere step
or an operator reads is held in the model state and advanced once per
atmosphere step; a field read only when initializing is not kept. A field
read by several components gives all of them the same sample.

The modules here hold the parameters of the processes (their correlation
lengths and times) and no simulation state.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import networks
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
import numpy as np
from terrax.core import units

# Samples of random fields by name.
Samples = dict[str, cx.Field]
# States of random fields by name.
RandomStates = dict[str, pending_random_processes.VectorizedRandomFieldState]


@dataclasses.dataclass
class RandomFieldConfig:
  """Gaussian random fields over a range of length and time scales.

  One entry of a model's `random_fields`. Its sample has `n_fields` fields
  on the model grid, each of unit variance.

  Parameters:
    n_fields: Number of fields, with scales spaced between the extremes.
    min_time_hours: Shortest correlation time.
    max_time_hours: Longest correlation time.
    min_length_km: Shortest correlation length.
    max_length_km: Longest correlation length.
    power: Power of the spectral variance profile.
  """

  n_fields: int = 20
  min_time_hours: float = 1
  max_time_hours: float = 117
  min_length_km: float = 85
  max_length_km: float = 10_000
  power: float = 4.0

  def __post_init__(self):
    networks.check_positive(
        n_fields=self.n_fields,
        min_time_hours=self.min_time_hours,
        min_length_km=self.min_length_km,
    )
    if self.min_time_hours > self.max_time_hours:
      raise ValueError(
          f'min_time_hours {self.min_time_hours} exceeds max_time_hours'
          f' {self.max_time_hours}.'
      )
    if self.min_length_km > self.max_length_km:
      raise ValueError(
          f'min_length_km {self.min_length_km} exceeds max_length_km'
          f' {self.max_length_km}.'
      )

  def build(
      self,
      grids: grids_lib.ModelGrids,
      physics_timestep: np.timedelta64,
      sim_units: units.SimUnits,
  ) -> RandomField:
    """Builds the random fields, advanced every physics timestep."""
    field = pending_random_processes.FunctionalVectorizedGaussianRandomField
    return RandomField(
        field.with_range_of_scales(
            ylm_map=grids.model,
            dt=physics_timestep,
            sim_units=sim_units,
            n_fields=self.n_fields,
            min_time_hrs=self.min_time_hours,
            max_time_hrs=self.max_time_hours,
            min_length_km=self.min_length_km,
            max_length_km=self.max_length_km,
            power=self.power,
            correlation_time_type=nnx.Param,
            correlation_length_type=nnx.Param,
        ),
        grids.model.lon_lat_grid,
    )


@final
class RandomField(nnx.Module):
  """Random fields sampled on a grid, whose state is held by the caller."""

  def __init__(
      self,
      process: pending_random_processes.FunctionalVectorizedGaussianRandomField,
      coord: cx.Coordinate,
  ):
    """Initializes the random fields.

    Args:
      process: The random process.
      coord: The grid samples are evaluated on.
    """
    self.process = process
    self.coord = coord

  def initial_state(
      self, rng: cx.Field
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns an unconditional sample of the process as a state."""
    return self.process.initial_state(rng)

  def advanced_state(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns `state` advanced by one step of the process."""
    return self.process.advanced_state(state)

  def sample(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> cx.Field:
    """Returns the sample of `state` on `coord`."""
    return self.process.values_of_state(state, self.coord)

  @property
  def sample_coord(self) -> cx.Coordinate:
    """The coordinate of samples: the fields' axis and `coord`."""
    shape = jax.eval_shape(
        lambda key: self.sample(self.initial_state(cx.field(key))),
        jax.random.key(0),
    )
    return shape.coordinate


def initial_random_states(
    fields: Mapping[str, RandomField], rng: cx.Field
) -> RandomStates:
  """Returns initial states of `fields`, from keys split from `rng` in order."""
  if not fields:
    return {}
  split = lambda k: tuple(jax.random.split(k, len(fields)))
  keys = cx.cmap(split)(rng)
  return {
      name: field.initial_state(key)
      for (name, field), key in zip(fields.items(), keys)
  }


def advanced_random_states(
    fields: Mapping[str, RandomField], states: RandomStates
) -> RandomStates:
  """Returns the states of `fields` in `states`, advanced by one step."""
  return {k: field.advanced_state(states[k]) for k, field in fields.items()}


def random_samples(
    fields: Mapping[str, RandomField], states: RandomStates
) -> Samples:
  """Returns the samples of the states of `fields` in `states`, by name."""
  return {k: field.sample(states[k]) for k, field in fields.items()}


def check_random_fields(
    component: str, names: Sequence[str], available: Collection[str]
) -> None:
  """Raises if a component reads random fields not in `available`.

  Args:
    component: Name of the component, for error messages.
    names: Names of the random fields the component reads.
    available: Names of the model's random fields.
  """
  if unknown := [n for n in names if n not in available]:
    raise ValueError(
        f'{component} reads random fields {unknown} that are not defined,'
        f' available: {sorted(available)}.'
    )
