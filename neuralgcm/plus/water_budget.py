"""The water budget of every atmosphere step.

The net surface water flux, precipitation plus evaporation (P+E), is
diagnosed from the moisture tendencies of learned physics in each step.
Optionally, evaporation is observed by an operator and precipitation
diagnosed as the remainder, and both are accumulated over intervals.

Sign convention: fluxes are positive downward, as in ERA5. Precipitation is
positive and evaporation is negative, so P+E is their sum and is positive
where the column loses water.

Time convention: the budget of a step from T to T + timestep is computed
from the tendencies and prognostics at T, and stored in the model state at
T + timestep. See `atmosphere_step.AtmosphereStep`.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus import build_context
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus.terrax_pending import diagnostics as pending_diagnostics
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.core import coordinates
from terrax.core import transforms
from terrax.core import units

P_PLUS_E_KEY = operators_lib.P_PLUS_E_KEY
_PRECIPITATION = 'total_precipitation'
_EVAPORATION = 'total_evaporation'

State = prognostics_lib.State


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WaterBudgetState:
  """Diagnostic state of a `WaterBudget`, opaque outside of it.

  Held in a model state at time T, it describes the atmosphere steps up to
  T.

  Attributes:
    p_plus_e: Precipitation plus evaporation rate of the step that ended at
      T, or zeros in an initial state.
    accumulation: State of the accumulation over intervals, if any.
  """

  p_plus_e: cx.Field
  accumulation: pending_diagnostics.IntervalDiagnosticState | None


@final
class WaterAccumulation(nnx.Module):
  """Accumulates precipitation and evaporation over intervals.

  In each atmosphere step, evaporation is observed by an operator and
  precipitation is P+E minus that evaporation. Each is multiplied by the
  duration of the step and divided by the density of water, giving a depth
  of water, and added to running totals. Values are `total_precipitation`
  and `total_evaporation` over each interval, suffixed by the interval's
  name.

  The total of an interval in a model state at time T covers the interval
  ending at T. Before the model has run for a whole interval, it is the
  partial sum since the initial state, which is zero.

  Evaporation is observed from the prognostics at the start of each step,
  like the tendencies that P+E is diagnosed from. Observing the same
  operator on a model state instead gives evaporation at the end of the
  step, so the two differ by one step.
  """

  def __init__(
      self,
      *,
      evaporation_operator: operators_lib.Operator,
      evaporation_key: str,
      grid: coordinates.LonLatGrid,
      intervals: Mapping[str, np.timedelta64],
      resolution: np.timedelta64,
      timestep: np.timedelta64,
      sim_units: units.SimUnits,
  ):
    """Initializes the accumulation.

    Args:
      evaporation_operator: Observes evaporation.
      evaporation_key: Name of evaporation observed by the operator.
      grid: Grid of the accumulated values.
      intervals: Accumulation intervals by name.
      resolution: Duration of the sub-intervals accumulated.
      timestep: Duration of one atmosphere step.
      sim_units: Simulation units.
    """
    self.evaporation_operator = evaporation_operator
    self.evaporation_key = evaporation_key
    self.grid = grid
    self.timestep = timestep
    self.sim_units = sim_units
    # The totals of a step are computed in `step`, so the interval
    # diagnostic takes them unchanged.
    self.interval = pending_diagnostics.FunctionalIntervalDiagnostic(
        transforms.Identity(),
        {_PRECIPITATION: grid, _EVAPORATION: grid},
        interval=dict(intervals),
        resolution=resolution,
    )

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the evaporation operator reads."""
    return self.evaporation_operator.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields the evaporation operator reads."""
    return self.evaporation_operator.random_fields

  @property
  def value_names(self) -> tuple[str, ...]:
    """Names of the accumulated values."""
    return tuple(self.values(self.initial_state()))

  def initial_state(self) -> pending_diagnostics.IntervalDiagnosticState:
    """Returns the state before any step, of zeros."""
    return self.interval.initial_state()

  def step(
      self,
      state: pending_diagnostics.IntervalDiagnosticState,
      p_plus_e: cx.Field,
      p_plus_e_recomputed: cx.Field,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
  ) -> pending_diagnostics.IntervalDiagnosticState:
    """Returns `state` with the totals of one atmosphere step added.

    Args:
      state: The state at the start of the step.
      p_plus_e: Precipitation plus evaporation rate of the step.
      p_plus_e_recomputed: The same rate from a second evaluation, see
        `WaterBudget.step`.
      prognostics: Prognostics at the start of the step.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
    """
    evaporation = self.evaporation_operator.observe(
        prognostics,
        forcing_values,
        samples,
        {P_PLUS_E_KEY: p_plus_e},
        {self.evaporation_key: self.grid},
    )[self.evaporation_key]
    # A mass flux times the step's duration, over the density of water, is
    # a depth of water. The arithmetic follows terrax's
    # ExtractPrecipitationAndEvaporation, so results match it bit for bit.
    timestep = units.nondimensionalize_timedelta64(
        self.timestep, self.sim_units
    )
    to_depth = timestep / self.sim_units.water_density
    totals = {
        _PRECIPITATION: (p_plus_e_recomputed - evaporation) * to_depth,
        _EVAPORATION: evaporation * to_depth,
    }
    state = self.interval.updated_state(state, totals)
    timedelta = jdt.to_timedelta(self.timestep)
    return self.interval.clock_advanced_state(state, {'timedelta': timedelta})

  def values(self, state: pending_diagnostics.IntervalDiagnosticState) -> State:
    """Returns the totals over the intervals ending at the state's time."""
    return self.interval.values_of_state(state)


@final
class WaterBudget(nnx.Module):
  """Diagnoses the water budget of every atmosphere step.

  Its values are `precipitation_plus_evaporation_rate` of the latest step,
  and those of the accumulation, if any.
  """

  def __init__(
      self,
      *,
      extract_p_plus_e: atm_diagnostics.ExtractPrecipitationPlusEvaporation,
      grid: coordinates.LonLatGrid,
      accumulation: WaterAccumulation | None,
  ):
    """Initializes the water budget.

    Args:
      extract_p_plus_e: Computes precipitation plus evaporation from
        tendencies and prognostics.
      grid: Grid of precipitation plus evaporation.
      accumulation: Accumulation of precipitation and evaporation, if any.
    """
    self.extract_p_plus_e = extract_p_plus_e
    self.grid = grid
    self.accumulation = accumulation

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables read in a step."""
    if self.accumulation is None:
      return ()
    return self.accumulation.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples are read in a step."""
    if self.accumulation is None:
      return ()
    return self.accumulation.random_fields

  def initial_state(self) -> WaterBudgetState:
    """Returns the state before any step, of zeros."""
    accumulation = self.accumulation
    return WaterBudgetState(
        p_plus_e=cx.field(jnp.zeros(self.grid.shape), self.grid),
        accumulation=(
            None if accumulation is None else accumulation.initial_state()
        ),
    )

  def step(
      self,
      state: WaterBudgetState,
      tendencies: State,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
  ) -> WaterBudgetState:
    """Returns the state after one atmosphere step.

    Args:
      state: The state at the start of the step.
      tendencies: Tendencies of the step, from learned physics.
      prognostics: Prognostics at the start of the step.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
    """
    extracted = self.extract_p_plus_e(tendencies, prognostics=prognostics)
    p_plus_e = extracted[P_PLUS_E_KEY]
    accumulation = state.accumulation
    if self.accumulation is not None:
      assert accumulation is not None  # Created by `initial_state`.
      # P+E is evaluated a second time for the accumulated precipitation,
      # as terrax does. The two are the same quantity, but compiled code
      # rounds the precipitation differently when it comes from the value
      # that is also stored and read by the operator: by one unit in the
      # last place at a few points, which would break bitwise agreement
      # with the terrax model.
      recomputed = self.extract_p_plus_e(tendencies, prognostics=prognostics)
      accumulation = self.accumulation.step(
          accumulation,
          p_plus_e,
          recomputed[P_PLUS_E_KEY],
          prognostics,
          forcing_values,
          samples,
      )
    return WaterBudgetState(p_plus_e=p_plus_e, accumulation=accumulation)

  def values(self, state: WaterBudgetState) -> State:
    """Returns the nondimensional diagnostic values of `state`, by name."""
    values = {P_PLUS_E_KEY: state.p_plus_e}
    if self.accumulation is not None:
      assert state.accumulation is not None  # Created by `initial_state`.
      values |= self.accumulation.values(state.accumulation)
    return values


@dataclasses.dataclass
class AccumulationConfig:
  """Configuration of precipitation and evaporation accumulated over intervals.

  Evaporation is observed by an operator every atmosphere step, and
  precipitation diagnosed from it and the moisture tendencies. Values are
  `total_precipitation` and `total_evaporation` accumulated over each
  interval, as depths of water, suffixed by the interval's name. In a model
  state at time T they cover the interval ending at T; see
  `WaterAccumulation` for the timing of evaporation and the values before a
  whole interval has passed.

  Parameters:
    operator: Key of the operator observing evaporation.
    intervals: Accumulation intervals by name, such as `{6hr: 6h}`.
    resolution: Duration of the sub-intervals accumulated.
    evaporation_key: Name of evaporation observed by the operator.
    observed_as: Key of an operator observing the accumulated values, if
      any. They are also observed under `diagnostics`.
  """

  operator: str
  intervals: dict[str, str]
  resolution: str
  evaporation_key: str = 'mean_evaporation_rate'
  observed_as: str | None = None

  def __post_init__(self):
    if not self.intervals:
      raise ValueError('Accumulation needs an interval.')
    resolution = self._resolution()
    if resolution <= np.timedelta64(0, 's'):
      raise ValueError(f'resolution must be positive, got {self.resolution!r}.')
    for name, interval in self._intervals().items():
      if interval <= np.timedelta64(0, 's') or interval % resolution:
        raise ValueError(
            f'Interval {name!r} of {self.intervals[name]!r} must be a positive'
            f' multiple of the resolution {self.resolution!r}.'
        )

  def _intervals(self) -> dict[str, np.timedelta64]:
    return {
        k: timesteps_lib.parse_timedelta(v) for k, v in self.intervals.items()
    }

  def _resolution(self) -> np.timedelta64:
    return timesteps_lib.parse_timedelta(self.resolution)

  @property
  def operator_keys(self) -> list[str]:
    """Keys of the operators observing the accumulated values."""
    return [] if self.observed_as is None else [self.observed_as]

  def validate(
      self, operators: Mapping[str, operators_lib.OperatorConfig]
  ) -> None:
    """Raises unless `operators` has an evaporation operator predicting it."""
    if self.operator not in operators:
      raise ValueError(
          f'The accumulation reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    operators_lib.check_operator_variables(
        'The accumulation',
        self.operator,
        {self.evaporation_key},
        {k: op.surface_variables for k, op in operators.items()},
    )

  def build_observers(
      self, accumulation: WaterAccumulation
  ) -> dict[str, operators_lib.Operator]:
    """Builds the operators observing the values of `accumulation`."""
    return {
        k: operators_lib.DiagnosticsOperator(accumulation.value_names)
        for k in self.operator_keys
    }

  def build(
      self,
      context: build_context.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> WaterAccumulation:
    """Builds the accumulation, see `WaterBudgetConfig.build`."""
    return WaterAccumulation(
        evaporation_operator=operators[self.operator],
        evaporation_key=self.evaporation_key,
        grid=context.grid,
        intervals=self._intervals(),
        resolution=self._resolution(),
        timestep=context.physics_timestep,
        sim_units=context.sim_units,
    )


@dataclasses.dataclass
class WaterBudgetConfig:
  """Configuration of the water budget diagnosed in every atmosphere step.

  The precipitation plus evaporation rate implied by the moisture tendencies
  of the step is diagnosed as `precipitation_plus_evaporation_rate`, which
  water budget constraints of operators read. Fluxes are positive downward:
  precipitation is positive and evaporation negative. In a model state at
  time T, the rate is that of the step ending at T, and zero in an initial
  state.

  Parameters:
    accumulation: Precipitation and evaporation accumulated over intervals,
      if any.
  """

  accumulation: AccumulationConfig | None = None

  @property
  def operator_keys(self) -> list[str]:
    """Keys of the operators observing values of the water budget."""
    if self.accumulation is None:
      return []
    return self.accumulation.operator_keys

  def validate(
      self, operators: Mapping[str, operators_lib.OperatorConfig]
  ) -> None:
    """Raises unless the model's `operators` suit the water budget."""
    if self.accumulation is not None:
      self.accumulation.validate(operators)

  def build_observers(
      self, water_budget: WaterBudget
  ) -> dict[str, operators_lib.Operator]:
    """Builds the operators observing values of `water_budget`.

    Args:
      water_budget: The water budget built by `build`.
    """
    if self.accumulation is None:
      return {}
    assert water_budget.accumulation is not None  # Built by `build`.
    return self.accumulation.build_observers(water_budget.accumulation)

  def build(
      self,
      context: build_context.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> WaterBudget:
    """Builds the water budget.

    Args:
      context: What the model's components are built from.
      operators: Observation operators of the model, by key.
    """
    extract_p_plus_e = atm_diagnostics.ExtractPrecipitationPlusEvaporation(
        ylm_map=context.grids.model,
        levels=context.grids.levels,
        moisture_species=context.tracers,
        sim_units=context.sim_units,
    )
    accumulation = None
    if self.accumulation is not None:
      accumulation = self.accumulation.build(context, operators)
    return WaterBudget(
        extract_p_plus_e=extract_p_plus_e,
        grid=context.grid,
        accumulation=accumulation,
    )
