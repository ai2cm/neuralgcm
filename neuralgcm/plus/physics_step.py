"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import water_budget as water_budget_lib
import numpy as np

State = dict[str, cx.Field]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhysicsStepState:
  """State of a `PhysicsStep` besides prognostics, opaque outside of it.

  Attributes:
    randomness: States of the random fields of learned physics.
    water_budget: Diagnostic state of the water budget, if it is diagnosed.
  """

  randomness: features_lib.RandomStates
  water_budget: water_budget_lib.WaterBudgetState | None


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


@final
class PhysicsStep(nnx.Module):
  """Advances prognostics by one physics timestep.

  A step, in order:

  1. slices the forcings at the time of the prognostics and samples the
     random fields of learned physics;
  2. computes tendencies of every prognostic with `learned_physics`;
  3. updates the water budget, if any, from the tendencies and the
     prognostics at the start of the step;
  4. integrates the tendencies with the dynamical core and advances `time`;
  5. advances the clock of the water budget and the random fields of learned
     physics, which therefore take one value per physics step.
  """

  def __init__(
      self,
      *,
      learned_physics: features_lib.Component,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      water_budget: water_budget_lib.WaterBudget | None,
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      water_budget: Diagnoses the water budget of the step, if any.
    """
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.water_budget = water_budget

  @property
  def forcing_reads(self) -> tuple[features_lib.ForcingRead, ...]:
    """The forcing variables the step reads."""
    reads = tuple(self.learned_physics.forcing_reads)
    if self.water_budget is not None:
      reads += self.water_budget.forcing_reads
    return reads

  def initial_state(self, rng: cx.Field) -> PhysicsStepState:
    """Returns the initial state, sampling random fields from `rng`."""
    water_budget = self.water_budget
    return PhysicsStepState(
        randomness=features_lib.initial_random_states(
            self.learned_physics.randomness, rng
        ),
        water_budget=(
            None if water_budget is None else water_budget.initial_state()
        ),
    )

  def __call__(
      self,
      prognostics: State,
      state: PhysicsStepState,
      forcings: features_lib.Forcings,
      shared_samples: features_lib.Samples,
  ) -> tuple[State, PhysicsStepState]:
    """Returns prognostics and state advanced by one physics step.

    Args:
      prognostics: Prognostics at the start of the step.
      state: State of the step at its start.
      forcings: Forcing datasets covering the step.
      shared_samples: Samples of the shared random fields at the start of the
        step.

    Returns:
      Prognostics and state at the end of the step.
    """
    time = prognostics['time']
    learned_physics = self.learned_physics
    randomness = learned_physics.randomness
    tendencies = learned_physics(
        prognostics,
        features_lib.sliced_forcings(
            learned_physics.forcing_reads, forcings, time
        ),
        shared_samples
        | features_lib.random_samples(randomness, state.randomness),
    )
    expected_keys = set(prognostics) - {'time'}
    if set(tendencies) != expected_keys:
      raise ValueError(
          'learned physics must return tendencies of every prognostic'
          f' {sorted(expected_keys)}, got {sorted(tendencies)}.'
      )
    check_coordinates(
        tendencies,
        {k: v.coordinate for k, v in prognostics.items()},
        'Tendency of',
    )
    water_budget_state = state.water_budget
    if self.water_budget is not None:
      assert water_budget_state is not None  # Created by `initial_state`.
      water_budget_state = self.water_budget.updated_state(
          water_budget_state,
          tendencies,
          prognostics,
          features_lib.sliced_forcings(
              self.water_budget.forcing_reads, forcings, time
          ),
          shared_samples,
      )

    advanced = {k: v for k, v in prognostics.items() if k != 'time'}
    advanced = self.dycore.step(advanced, tendencies)
    advanced['time'] = time + self.timestep

    if self.water_budget is not None:
      assert water_budget_state is not None  # Created by `initial_state`.
      water_budget_state = self.water_budget.clock_advanced_state(
          water_budget_state
      )
    return advanced, PhysicsStepState(
        randomness=features_lib.advanced_random_states(
            randomness, state.randomness
        ),
        water_budget=water_budget_state,
    )

  def diagnostic_values(self, state: PhysicsStepState) -> State:
    """Returns nondimensional diagnostic values of `state`, by name."""
    if self.water_budget is None:
      return {}
    assert state.water_budget is not None  # Created by `initial_state`.
    return self.water_budget.values(state.water_budget)
