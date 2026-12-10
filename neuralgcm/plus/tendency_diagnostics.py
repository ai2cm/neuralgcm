"""Diagnostics of the tendencies of every physics step, configured by type."""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any

from neuralgcm.plus import features as features_lib
from neuralgcm.plus import registry
from neuralgcm.plus import timesteps as timesteps_lib
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.core import diagnostics
from terrax.core import typing

P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'


class TendencyDiagnosticConfig(abc.ABC):
  """Configuration of a diagnostic of physics step tendencies."""

  @abc.abstractmethod
  def build(
      self,
      context: features_lib.FeatureContext,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> diagnostics.DiagnosticModule:
    """Builds the diagnostic.

    Args:
      context: Pieces shared by components of the model.
      operators: Observation operators of the model, by key.
    """


TENDENCY_DIAGNOSTICS: registry.Registry[TendencyDiagnosticConfig] = (
    registry.Registry('Tendency diagnostic')
)


def _extract_p_plus_e(context: features_lib.FeatureContext):
  return atm_diagnostics.ExtractPrecipitationPlusEvaporation(
      ylm_map=context.grids.model,
      levels=context.grids.levels,
      moisture_species=context.tracers,
      sim_units=context.sim_units,
  )


@TENDENCY_DIAGNOSTICS.register('precipitation_plus_evaporation')
@dataclasses.dataclass
class PrecipitationPlusEvaporationConfig(TendencyDiagnosticConfig):
  """Precipitation plus evaporation rate implied by moisture tendencies.

  Its value, `precipitation_plus_evaporation_rate`, is shared, as read by
  water budget constraints of operators.
  """

  def build(self, context, operators):
    del operators  # unused
    return diagnostics.InstantDiagnostic(
        _extract_p_plus_e(context), {P_PLUS_E_KEY: context.grid}
    )


@TENDENCY_DIAGNOSTICS.register('precipitation_and_evaporation')
@dataclasses.dataclass
class PrecipitationAndEvaporationConfig(TendencyDiagnosticConfig):
  """Precipitation and evaporation totals accumulated over intervals.

  Evaporation is observed by an operator every physics step, and
  precipitation diagnosed from it and the moisture tendencies. Values are
  `total_precipitation` and `total_evaporation` accumulated over each
  interval, suffixed by the interval's name.

  Parameters:
    operator: Key of the operator observing evaporation.
    intervals: Accumulation intervals by name, such as `{6hr: 6h}`.
    resolution: Duration of the sub-intervals accumulated.
    evaporation_key: Name of evaporation observed by the operator.
  """

  operator: str
  intervals: dict[str, str]
  resolution: str
  evaporation_key: str = 'mean_evaporation_rate'

  def build(self, context, operators):
    if self.operator not in operators:
      raise ValueError(
          f'Precipitation and evaporation reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    grid = context.grid
    extract = atm_diagnostics.ExtractPrecipitationAndEvaporation(
        observation_operator=operators[self.operator],
        operator_query={self.evaporation_key: grid},
        extract_p_plus_e=_extract_p_plus_e(context),
        prognostics_arg_key='prognostics',
        dt=context.physics_timestep,
        evaporation_key=self.evaporation_key,
        output_precipitation_key='total_precipitation',
        output_evaporation_key='total_evaporation',
        evaporation_scaling='cumulative',
        precipitation_scaling='cumulative',
        sim_units=context.sim_units,
    )
    return diagnostics.IntervalDiagnostic(
        extract,
        {'total_precipitation': grid, 'total_evaporation': grid},
        interval={
            k: timesteps_lib.parse_timedelta(v)
            for k, v in self.intervals.items()
        },
        resolution=timesteps_lib.parse_timedelta(self.resolution),
    )


@dataclasses.dataclass
class TendencyDiagnosticSelector:
  """A tendency diagnostic chosen by type name.

  Parameters:
    type: Registered diagnostic type.
    config: Parameters of the diagnostic type.
    observed_as: Key of an operator observing the diagnostic's values, if
      any. Values of every diagnostic are also observed under `diagnostics`.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)
  observed_as: str | None = None

  def __post_init__(self):
    self._diagnostic = TENDENCY_DIAGNOSTICS.from_dict(self.type, self.config)

  def build(self, context, operators) -> diagnostics.DiagnosticModule:
    return self._diagnostic.build(context, operators)
