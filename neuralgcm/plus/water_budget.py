"""The water budget of every physics step.

Precipitation plus evaporation is diagnosed from the moisture tendencies of
the step. Optionally, evaporation is observed by an operator and
precipitation diagnosed as the remainder, and both are accumulated over
intervals.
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
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus.terrax_pending import diagnostics as pending_diagnostics
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.core import coordinates
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units

P_PLUS_E_KEY = operators_lib.P_PLUS_E_KEY
_PRECIPITATION = 'total_precipitation'
_EVAPORATION = 'total_evaporation'

State = features_lib.State


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WaterBudgetState:
  """Diagnostic state of a `WaterBudget`, opaque outside of it.

  Attributes:
    p_plus_e: Precipitation plus evaporation rate of the latest physics step,
      or zeros before the first.
    accumulation: State of the accumulation over intervals, if any.
  """

  p_plus_e: cx.Field
  accumulation: pending_diagnostics.IntervalDiagnosticState | None


class _BoundOperator:
  """An operator with every argument but prognostics and query given."""

  def __init__(
      self,
      operator: operators_lib.Operator,
      forcing_values: features_lib.ForcingValues,
      samples: features_lib.Samples,
      diagnostics: State,
  ):
    self._operator = operator
    self._side_inputs = (forcing_values, samples, diagnostics)

  def observe(self, inputs: State, query: typing.Query) -> dict[str, cx.Field]:
    return self._operator.observe(inputs, *self._side_inputs, query)


@final
class WaterAccumulation(nnx.Module):
  """Accumulates precipitation and evaporation over intervals.

  Evaporation is observed by an operator at the start of every physics step,
  given the precipitation plus evaporation of that step, and precipitation is
  the remainder. Values are `total_precipitation` and `total_evaporation`
  accumulated over each interval, suffixed by the interval's name.
  """

  def __init__(
      self,
      *,
      evaporation_operator: operators_lib.Operator,
      evaporation_key: str,
      extract_p_plus_e: atm_diagnostics.ExtractPrecipitationPlusEvaporation,
      grid: coordinates.LonLatGrid,
      intervals: Mapping[str, np.timedelta64],
      resolution: np.timedelta64,
      timestep: np.timedelta64,
      sim_units: units.SimUnits,
  ):
    """Initializes the accumulation.

    Args:
      evaporation_operator: Observes evaporation. It must have no random
        fields of its own, since those advance with the model's operators.
      evaporation_key: Name of evaporation observed by the operator.
      extract_p_plus_e: Computes precipitation plus evaporation.
      grid: Grid of the accumulated values.
      intervals: Accumulation intervals by name.
      resolution: Duration of the sub-intervals accumulated.
      timestep: Duration of one physics step.
      sim_units: Simulation units.
    """
    if evaporation_operator.randomness:
      raise ValueError(
          'The operator observing evaporation in the physics step has random'
          f' fields of its own, {sorted(evaporation_operator.randomness)}.'
      )
    self.evaporation_operator = evaporation_operator
    self.evaporation_key = evaporation_key
    self.extract_p_plus_e = extract_p_plus_e
    self.grid = grid
    self.timestep = timestep
    self.sim_units = sim_units
    # Values are computed in `updated_state`, which needs the side inputs of
    # the operator, so the interval diagnostic extracts them unchanged.
    self.interval = pending_diagnostics.FunctionalIntervalDiagnostic(
        transforms.Identity(),
        {_PRECIPITATION: grid, _EVAPORATION: grid},
        interval=dict(intervals),
        resolution=resolution,
    )

  @property
  def forcing_reads(self) -> tuple[features_lib.ForcingRead, ...]:
    """The forcing variables the evaporation operator reads."""
    return self.evaporation_operator.forcing_reads

  @property
  def value_names(self) -> tuple[str, ...]:
    """Names of the accumulated values."""
    return tuple(self.values(self.initial_state()))

  def initial_state(self) -> pending_diagnostics.IntervalDiagnosticState:
    """Returns the state before any step, of zeros."""
    return self.interval.initial_state()

  def updated_state(
      self,
      state: pending_diagnostics.IntervalDiagnosticState,
      tendencies: State,
      prognostics: State,
      p_plus_e: cx.Field,
      forcing_values: features_lib.ForcingValues,
      samples: features_lib.Samples,
  ) -> pending_diagnostics.IntervalDiagnosticState:
    """Returns `state` with the totals of one physics step accumulated.

    Args:
      state: The state to update.
      tendencies: Tendencies of the step.
      prognostics: Prognostics at the start of the step.
      p_plus_e: Precipitation plus evaporation rate of the step.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of shared random fields at the start of the step.
    """
    operator = _BoundOperator(
        self.evaporation_operator,
        forcing_values,
        samples,
        {P_PLUS_E_KEY: p_plus_e},
    )
    extract = atm_diagnostics.ExtractPrecipitationAndEvaporation(
        # Annotated as a terrax operator, of which only `observe` is called.
        observation_operator=operator,  # pyrefly: ignore[bad-argument-type]
        operator_query={self.evaporation_key: self.grid},
        extract_p_plus_e=self.extract_p_plus_e,
        prognostics_arg_key='prognostics',
        dt=self.timestep,
        evaporation_key=self.evaporation_key,
        output_precipitation_key=_PRECIPITATION,
        output_evaporation_key=_EVAPORATION,
        evaporation_scaling='cumulative',
        precipitation_scaling='cumulative',
        sim_units=self.sim_units,
    )
    totals = extract(tendencies, prognostics=prognostics)
    return self.interval.updated_state(state, totals)

  def clock_advanced_state(
      self, state: pending_diagnostics.IntervalDiagnosticState
  ) -> pending_diagnostics.IntervalDiagnosticState:
    """Returns `state` with its clock advanced by one physics step."""
    timedelta = jdt.to_timedelta(self.timestep)
    return self.interval.clock_advanced_state(state, {'timedelta': timedelta})

  def values(self, state: pending_diagnostics.IntervalDiagnosticState) -> State:
    """Returns the totals over the last completed intervals."""
    return self.interval.values_of_state(state)


@final
class WaterBudget(nnx.Module):
  """Diagnoses the water budget of every physics step.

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
  def forcing_reads(self) -> tuple[features_lib.ForcingRead, ...]:
    """The forcing variables read when the state is updated."""
    if self.accumulation is None:
      return ()
    return self.accumulation.forcing_reads

  def initial_state(self) -> WaterBudgetState:
    """Returns the state before any step."""
    accumulation = self.accumulation
    return WaterBudgetState(
        p_plus_e=cx.field(jnp.zeros(self.grid.shape), self.grid),
        accumulation=(
            None if accumulation is None else accumulation.initial_state()
        ),
    )

  def updated_state(
      self,
      state: WaterBudgetState,
      tendencies: State,
      prognostics: State,
      forcing_values: features_lib.ForcingValues,
      samples: features_lib.Samples,
  ) -> WaterBudgetState:
    """Returns `state` updated with the water budget of one physics step.

    Args:
      state: The state to update.
      tendencies: Tendencies of the step.
      prognostics: Prognostics at the start of the step.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of shared random fields at the start of the step.
    """
    extracted = self.extract_p_plus_e(tendencies, prognostics=prognostics)
    p_plus_e = extracted[P_PLUS_E_KEY]
    accumulation = state.accumulation
    if self.accumulation is not None:
      assert accumulation is not None  # Created by `initial_state`.
      accumulation = self.accumulation.updated_state(
          accumulation,
          tendencies,
          prognostics,
          p_plus_e,
          forcing_values,
          samples,
      )
    return WaterBudgetState(p_plus_e=p_plus_e, accumulation=accumulation)

  def clock_advanced_state(self, state: WaterBudgetState) -> WaterBudgetState:
    """Returns `state` with its clock advanced by one physics step."""
    if self.accumulation is None:
      return state
    assert state.accumulation is not None  # Created by `initial_state`.
    return WaterBudgetState(
        p_plus_e=state.p_plus_e,
        accumulation=self.accumulation.clock_advanced_state(state.accumulation),
    )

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

  Evaporation is observed by an operator every physics step, and
  precipitation diagnosed from it and the moisture tendencies. Values are
  `total_precipitation` and `total_evaporation` accumulated over each
  interval, suffixed by the interval's name.

  Parameters:
    operator: Key of the operator observing evaporation. It must have no
      random fields of its own.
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
    """Raises unless `operators` has a suitable evaporation operator."""
    if self.operator not in operators:
      raise ValueError(
          f'The accumulation reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    if operators[self.operator].has_own_randomness:
      raise ValueError(
          f'Operator {self.operator!r} observes evaporation in the physics'
          ' step, so it cannot have random fields of its own; use shared'
          ' randomness.'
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
      parts: features_lib.FeatureParts,
      operators: Mapping[str, operators_lib.Operator],
      extract_p_plus_e: atm_diagnostics.ExtractPrecipitationPlusEvaporation,
  ) -> WaterAccumulation:
    """Builds the accumulation, see `WaterBudgetConfig.build`."""
    if self.operator not in operators:
      raise ValueError(
          f'The accumulation reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    return WaterAccumulation(
        evaporation_operator=operators[self.operator],
        evaporation_key=self.evaporation_key,
        extract_p_plus_e=extract_p_plus_e,
        grid=parts.grid,
        intervals=self._intervals(),
        resolution=self._resolution(),
        timestep=parts.physics_timestep,
        sim_units=parts.sim_units,
    )


@dataclasses.dataclass
class WaterBudgetConfig:
  """Configuration of the water budget diagnosed in every physics step.

  The precipitation plus evaporation rate implied by the moisture tendencies
  of the step is diagnosed as `precipitation_plus_evaporation_rate`, which
  water budget constraints of operators read.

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
      parts: features_lib.FeatureParts,
      operators: Mapping[str, operators_lib.Operator],
  ) -> WaterBudget:
    """Builds the water budget.

    Args:
      parts: Parts that the features of the model are built from.
      operators: Observation operators of the model, by key.
    """
    extract_p_plus_e = atm_diagnostics.ExtractPrecipitationPlusEvaporation(
        ylm_map=parts.grids.model,
        levels=parts.grids.levels,
        moisture_species=parts.tracers,
        sim_units=parts.sim_units,
    )
    accumulation = None
    if self.accumulation is not None:
      accumulation = self.accumulation.build(parts, operators, extract_p_plus_e)
    return WaterBudget(
        extract_p_plus_e=extract_p_plus_e,
        grid=parts.grid,
        accumulation=accumulation,
    )
