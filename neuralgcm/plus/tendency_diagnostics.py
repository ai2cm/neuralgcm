"""Diagnostics of the tendencies of every physics step, configured by type."""

from __future__ import annotations

import abc
from collections.abc import Collection, Mapping
import dataclasses
from typing import Any

from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_summary
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import registry
from neuralgcm.plus import shared_values as shared_values_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.core import diagnostics
from terrax.core import typing

P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'
ENERGY_RESIDUALS = 'energy_residuals'
IMBALANCE_KEY = 'imbalance'
_CLOUD_ICE = 'specific_cloud_ice_water_content'


class TendencyDiagnosticConfig(abc.ABC):
  """Configuration of a diagnostic of physics step tendencies."""

  @abc.abstractmethod
  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the diagnostic reads."""

  @abc.abstractmethod
  def build(
      self,
      parts: features_lib.FeatureParts,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> diagnostics.DiagnosticModule:
    """Builds the diagnostic.

    Args:
      parts: Parts that the features of the model are built from.
      operators: Observation operators of the model, by key.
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

  Its value, `precipitation_plus_evaporation_rate`, is shared, as read by
  water budget constraints of operators.
  """

  def check(self, summary):
    del summary  # Reads nothing besides the tendencies.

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

  def check(self, summary):
    check_operator_variables(
        'Precipitation and evaporation',
        self.operator,
        {self.evaporation_key},
        summary,
    )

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


def check_operator_variables(
    component: str,
    operator: str,
    variables: Collection[str],
    summary: model_summary.ModelSummary,
) -> None:
  """Raises if `operator` is not configured or does not predict `variables`.

  Args:
    component: Description of the reading component used in errors.
    operator: Key of the operator read.
    variables: Variables read from the operator on the model's horizontal
      grid.
    summary: Summary of the model config.
  """
  if operator not in summary.operator_variables:
    raise ValueError(
        f'{component} reads operator {operator!r}, which is not configured;'
        f' operators: {sorted(summary.operator_variables)}.'
    )
  predicted = summary.operator_variables[operator]
  if missing := sorted(set(variables) - predicted):
    raise ValueError(
        f'{component} reads {missing} from operator {operator!r}, which'
        f' predicts {sorted(predicted)} on the horizontal grid.'
    )


def energy_flux_names(
    use_evaporation_for_latent_heat: bool,
    use_liquid_ice_moist_static_energy: bool,
) -> tuple[str, ...]:
  """Names of the energy fluxes terrax's energy residuals and budget read.

  These are the fields `ExtractEnergyResiduals` and
  `ExtractColumnEnergyBudget` of `terrax.atmosphere.diagnostics` require of
  their observation operator.

  Args:
    use_evaporation_for_latent_heat: Whether latent heat flux is derived from
      `mean_evaporation_rate` rather than read as `surface_latent_heat_flux`.
    use_liquid_ice_moist_static_energy: Whether column energy includes the
      latent heat of fusion of cloud ice, which needs `snowfall`.

  Returns:
    The flux names.
  """
  names = (
      'top_net_thermal_radiation',
      'top_net_solar_radiation',
      'surface_sensible_heat_flux',
      'surface_net_solar_radiation',
      'surface_net_thermal_radiation',
  )
  if use_evaporation_for_latent_heat:
    names += ('mean_evaporation_rate',)
  else:
    names += ('surface_latent_heat_flux',)
  if use_liquid_ice_moist_static_energy:
    names += ('snowfall',)
  return names


def check_energy_fluxes(
    component: str,
    operator: str,
    use_evaporation_for_latent_heat: bool,
    use_liquid_ice_moist_static_energy: bool,
    summary: model_summary.ModelSummary,
) -> None:
  """Raises if the model cannot provide what an energy budget reads.

  Args:
    component: Description of the reading component used in errors.
    operator: Key of the operator predicting the energy fluxes.
    use_evaporation_for_latent_heat: See `energy_flux_names`.
    use_liquid_ice_moist_static_energy: See `energy_flux_names`.
    summary: Summary of the model config.
  """
  check_operator_variables(
      component,
      operator,
      energy_flux_names(
          use_evaporation_for_latent_heat, use_liquid_ice_moist_static_energy
      ),
      summary,
  )
  tracers = ['specific_humidity']
  if use_liquid_ice_moist_static_energy:
    tracers.append(_CLOUD_ICE)
  if missing := [k for k in tracers if k not in summary.tracers]:
    raise ValueError(
        f'{component} reads tracers {missing}, which are not among the'
        f' model tracers {list(summary.tracers)}.'
    )


@TENDENCY_DIAGNOSTICS.register(ENERGY_RESIDUALS)
@dataclasses.dataclass
class EnergyResidualsConfig(TendencyDiagnosticConfig):
  """Column energy imbalance of the learned physics tendencies.

  Its value, `imbalance`, is the net energy flux into each column, top of
  atmosphere minus surface, less the rate of change of column energy implied
  by the tendencies, see `ExtractEnergyResiduals` of
  `terrax.atmosphere.diagnostics`. A `temperature_energy_balance` tendency
  fixer reads it from shared values.

  The fluxes are predicted by an operator from the prognostics at the start
  of the step, see `energy_flux_names` for their names. terrax reads
  radiative, sensible and latent heat fluxes and snowfall as accumulations
  over one hour (J m-2, and m of water for snowfall), the units of ERA5's
  hourly data, and evaporation as a rate. A model has at most one such
  diagnostic.

  Parameters:
    operator: Key of the operator predicting the energy fluxes.
    use_evaporation_for_latent_heat: Whether the latent heat flux is
      derived from `mean_evaporation_rate` rather than read as
      `surface_latent_heat_flux`.
    use_liquid_ice_moist_static_energy: Whether column energy includes the
      latent heat of fusion of cloud ice, which also reads `snowfall`. Needs
      a `specific_cloud_ice_water_content` tracer.
  """

  operator: str
  use_evaporation_for_latent_heat: bool = False
  use_liquid_ice_moist_static_energy: bool = False

  def check(self, summary):
    types = list(summary.tendency_diagnostic_types.values())
    if types.count(ENERGY_RESIDUALS) > 1:
      raise ValueError(
          f'A model has at most one {ENERGY_RESIDUALS!r} tendency diagnostic,'
          f' since its value {IMBALANCE_KEY!r} is shared by name; the tendency'
          f' diagnostics are {dict(summary.tendency_diagnostic_types)}.'
      )
    check_energy_fluxes(
        'Energy residuals',
        self.operator,
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
        summary,
    )

  def build(self, parts, operators):
    if self.operator not in operators:
      raise ValueError(
          f'Energy residuals reads operator {self.operator!r}, available:'
          f' {sorted(operators)}.'
      )
    grid = parts.grid
    names = energy_flux_names(
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
    )
    extract = atm_diagnostics.ExtractEnergyResiduals(
        ylm_map=parts.grids.model,
        levels=parts.grids.levels,
        sim_units=parts.sim_units,
        model_orography=parts.orography.model,
        observation_operator=operators[self.operator],
        energy_fluxes_query={k: grid for k in names},
        prognostics_arg_key='prognostics',
        use_evaporation_for_latent_heat=self.use_evaporation_for_latent_heat,
        use_liquid_ice_moist_static_energy=(
            self.use_liquid_ice_moist_static_energy
        ),
    )
    return diagnostics.InstantDiagnostic(extract, {IMBALANCE_KEY: grid})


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

  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the diagnostic reads."""
    self._diagnostic.check(summary)

  def build(self, parts, operators) -> diagnostics.DiagnosticModule:
    return self._diagnostic.build(parts, operators)

  @property
  def operator_keys(self) -> tuple[str, ...]:
    """Keys of the operators observing the diagnostic's values."""
    return () if self.observed_as is None else (self.observed_as,)

  def build_observers(
      self,
      diagnostic: diagnostics.DiagnosticModule,
      shared: shared_values_lib.SharedValues,
  ) -> dict[str, typing.ObservationOperator]:
    """Operators observing the values of `diagnostic`, by `operator_keys`."""
    names = nnx_adapter.NnxAdapter(diagnostic).diagnostic_value_names()
    return {
        k: operators_lib.shared_values_operator(shared, names)
        for k in self.operator_keys
    }
