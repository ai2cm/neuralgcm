"""One step of the atmosphere: learned physics, fixers and the dynamical core.

It is not called a physics step because in atmospheric science "physics"
means the subgrid-scale processes alone, and this step also integrates the
resolved dynamics. Its duration is the *physics timestep*: the interval at
which learned physics is evaluated.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final

from flax import nnx
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import fixers as fixers_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import water_budget as water_budget_lib
import numpy as np

State = prognostics_lib.State


@final
class AtmosphereStep(nnx.Module):
  """Advances the prognostics by one atmosphere timestep.

  Given the prognostics at time T, a step:

  1. computes tendencies of every prognostic with `learned_physics`, from
     the prognostics, forcings and samples of random fields at T;
  2. diagnoses the water budget of the step, if any, from those tendencies
     and the prognostics at T;
  3. applies the tendency fixers in order, each given the prognostics,
     forcings and samples at T and the water budget values of this step;
  4. integrates the tendencies with the dynamical core, which adds the
     resolved dynamics over its own substeps and holds the learned
     tendencies fixed;
  5. applies the state fixers in order, on the model grid, each comparing
     the state with a value computed from the prognostics, forcings and
     samples at T and the water budget values of this step, and sets
     `time` to T + timestep.

  Time convention: prognostics are snapshots, tendencies and the water
  budget belong to a step. A step from T to T + timestep uses the tendencies
  evaluated at T, and its water budget is stored beside the prognostics at
  T + timestep. So the diagnostics of a model state at time T describe the
  step that ended at T, from T - timestep to T, and are zero in an initial
  state.
  """

  def __init__(
      self,
      *,
      learned_physics: components_lib.Component,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      water_budget: water_budget_lib.WaterBudget | None,
      tendency_fixers: Sequence[fixers_lib.TendencyFixer],
      state_fixers: Sequence[fixers_lib.StateFixer],
  ):
    """Initializes the step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one step, the physics timestep.
      water_budget: Diagnoses the water budget of the step, if any, from
        the tendencies before the tendency fixers.
      tendency_fixers: Adjust the tendencies before the dynamical core, given
        the prognostics, forcings and samples at the start of the step and
        the water budget values of the step, in order.
      state_fixers: Adjust the state after the dynamical core, on the model
        grid, given the prognostics, forcings and samples at the start of the
        step and the water budget values of the step, in order.
    """
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.water_budget = water_budget
    self.tendency_fixers = nnx.data(list(tendency_fixers))
    self.state_fixers = nnx.data(list(state_fixers))

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the step reads."""
    reads = tuple(self.learned_physics.forcing_reads)
    if self.water_budget is not None:
      reads += self.water_budget.forcing_reads
    for fixer in [*self.tendency_fixers, *self.state_fixers]:
      reads += fixer.forcing_reads
    return reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the step reads."""
    names = tuple(self.learned_physics.random_fields)
    if self.water_budget is not None:
      names += self.water_budget.random_fields
    for fixer in [*self.tendency_fixers, *self.state_fixers]:
      names += fixer.random_fields
    return tuple(dict.fromkeys(names))

  def initial_water_budget_state(
      self,
  ) -> water_budget_lib.WaterBudgetState | None:
    """Returns the water budget state before any step, if it is diagnosed."""
    if self.water_budget is None:
      return None
    return self.water_budget.initial_state()

  def __call__(
      self,
      prognostics: State,
      water_budget_state: water_budget_lib.WaterBudgetState | None,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
  ) -> tuple[State, water_budget_lib.WaterBudgetState | None]:
    """Returns the prognostics and water budget after one step.

    Args:
      prognostics: Prognostics at the start of the step.
      water_budget_state: Water budget state at the start of the step, if
        the water budget is diagnosed.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.

    Returns:
      Prognostics at the end of the step, and the water budget state with
      this step included.
    """
    time = prognostics['time']
    tendencies = self.learned_physics(prognostics, forcing_values, samples)
    expected_keys = set(prognostics) - {'time'}
    if set(tendencies) != expected_keys:
      raise ValueError(
          'learned physics must return tendencies of every prognostic'
          f' {sorted(expected_keys)}, got {sorted(tendencies)}.'
      )
    prognostics_lib.check_coordinates(
        tendencies,
        {k: v.coordinate for k, v in prognostics.items()},
        'Tendency of',
    )
    if self.water_budget is not None:
      assert water_budget_state is not None  # From the initial state.
      water_budget_state = self.water_budget.step(
          water_budget_state, tendencies, prognostics, forcing_values, samples
      )
    diagnostics = self.diagnostic_values(water_budget_state)
    for fixer in self.tendency_fixers:
      tendencies = fixer(
          tendencies, prognostics, forcing_values, samples, diagnostics
      )
    advanced = {k: v for k, v in prognostics.items() if k != 'time'}
    advanced = self.dycore.step(advanced, tendencies)
    for fixer in self.state_fixers:
      advanced = fixer(
          prognostics, advanced, forcing_values, samples, diagnostics
      )
    advanced['time'] = time + self.timestep
    return advanced, water_budget_state

  def diagnostic_values(
      self, water_budget_state: water_budget_lib.WaterBudgetState | None
  ) -> State:
    """Returns nondimensional diagnostic values, by name.

    Args:
      water_budget_state: The water budget state of a model state.

    Returns:
      Diagnostics of the step that ended at the time of that model state,
      or zeros if it is an initial state.
    """
    if self.water_budget is None:
      return {}
    assert water_budget_state is not None  # From the initial state.
    return self.water_budget.values(water_budget_state)
