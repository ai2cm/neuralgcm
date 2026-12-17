"""Diagnostics of the tendencies of every physics step, configured by type."""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any

from neuralgcm.plus import features as features_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import registry
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.core import diagnostics
from terrax.core import typing

P_PLUS_E_KEY = operators_lib.P_PLUS_E_KEY


class TendencyDiagnosticConfig(abc.ABC):
  """Configuration of a diagnostic of physics step tendencies."""

  @property
  @abc.abstractmethod
  def reads_operators(self) -> tuple[str, ...]:
    """Keys of the model's operators that the diagnostic reads."""

  @abc.abstractmethod
  def build(
      self,
      parts: features_lib.FeatureParts,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> diagnostics.DiagnosticModule:
    """Builds the diagnostic.

    Args:
      parts: Parts that the features of the model are built from.
      operators: Observation operators of the model, by key, among which
        are those of `reads_operators`. The diagnostic holds those it reads.
    """


TENDENCY_DIAGNOSTICS: registry.Registry[TendencyDiagnosticConfig] = (
    registry.Registry('Tendency diagnostic')
)


def _extract_p_plus_e(parts: features_lib.FeatureParts):
  return atm_diagnostics.ExtractPrecipitationPlusEvaporation(
      ylm_map=parts.grids.model,
      levels=parts.grids.levels,
      moisture_species=parts.tracers,
      sim_units=parts.sim_units,
  )


@TENDENCY_DIAGNOSTICS.register('precipitation_plus_evaporation')
@dataclasses.dataclass
class PrecipitationPlusEvaporationConfig(TendencyDiagnosticConfig):
  """Precipitation plus evaporation rate implied by moisture tendencies.

  Its value, `precipitation_plus_evaporation_rate`, is read by water budget
  constraints of operators.
  """

  @property
  def reads_operators(self) -> tuple[str, ...]:
    return ()

  def build(self, parts, operators):
    del operators  # unused
    return diagnostics.InstantDiagnostic(
        _extract_p_plus_e(parts), {P_PLUS_E_KEY: parts.grid}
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

  def __post_init__(self):
    if not self.intervals:
      raise ValueError('Precipitation and evaporation needs an interval.')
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
  def reads_operators(self) -> tuple[str, ...]:
    return (self.operator,)

  def build(self, parts, operators):
    if self.operator not in operators:
      raise ValueError(
          f'Precipitation and evaporation reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    grid = parts.grid
    extract = atm_diagnostics.ExtractPrecipitationAndEvaporation(
        observation_operator=operators[self.operator],
        operator_query={self.evaporation_key: grid},
        extract_p_plus_e=_extract_p_plus_e(parts),
        prognostics_arg_key='prognostics',
        dt=parts.physics_timestep,
        evaporation_key=self.evaporation_key,
        output_precipitation_key='total_precipitation',
        output_evaporation_key='total_evaporation',
        evaporation_scaling='cumulative',
        precipitation_scaling='cumulative',
        sim_units=parts.sim_units,
    )
    return diagnostics.IntervalDiagnostic(
        extract,
        {'total_precipitation': grid, 'total_evaporation': grid},
        interval=self._intervals(),
        resolution=self._resolution(),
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

  def build(self, parts, operators) -> diagnostics.DiagnosticModule:
    return self._diagnostic.build(parts, operators)

  @property
  def reads_operators(self) -> tuple[str, ...]:
    """Keys of the model's operators that the diagnostic reads."""
    return self._diagnostic.reads_operators

  @property
  def operator_keys(self) -> tuple[str, ...]:
    """Keys of the operators observing the diagnostic's values."""
    return () if self.observed_as is None else (self.observed_as,)

  def build_observers(
      self, diagnostic: diagnostics.DiagnosticModule
  ) -> dict[str, typing.ObservationOperator]:
    """Operators observing the values of `diagnostic`, by `operator_keys`."""
    return {
        k: operators_lib.diagnostic_values_operator(diagnostic)
        for k in self.operator_keys
    }
