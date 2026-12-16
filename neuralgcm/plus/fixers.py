"""Fixers that adjust the tendencies or state of every physics step, by type.

A tendency fixer adjusts the tendencies of learned physics after the tendency
diagnostics, from their values, such as removing an energy imbalance. A state
fixer restores a global quantity of the prognostics, such as dry air mass,
that the step should conserve but does not exactly. It runs after the
dynamical core, on the model grid, and compares the state at the end of the
step with a value computed from the prognostics at its start.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any, final

import coordax as cx
from flax import nnx
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_summary
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import registry
from neuralgcm.plus import shared_values as shared_values_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import fixers as atm_fixers
from terrax.core import coordinates
from terrax.core import spherical_harmonics
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]


@final
class TendencyFixer(nnx.Module):
  """Adjusts the tendencies of a physics step.

  `fixer` reads values of the tendency diagnostics of the step, keyed as in
  its `diagnostics_query`, from the shared values.
  """

  def __init__(self, *, fixer: atm_fixers.FixerModule):
    """Initializes the fixer.

    Args:
      fixer: Adjusts tendencies given diagnostic values and `prognostics=`
        the prognostics at the start of the step.
    """
    self.fixer = fixer

  @property
  def shared_keys(self) -> tuple[str, ...]:
    """Names of the shared values read."""
    return tuple(self.fixer.diagnostics_query)

  def __call__(
      self, tendencies: State, prognostics: State, shared: State
  ) -> State:
    """Returns `tendencies` adjusted.

    Args:
      tendencies: Nondimensional tendencies of learned physics.
      prognostics: Prognostics at the start of the step, including `time`.
      shared: Shared values, including those of every tendency diagnostic of
        the step.

    Returns:
      The adjusted tendencies.
    """
    values = {k: shared[k] for k in self.shared_keys}
    return self.fixer(values, tendencies, prognostics=prognostics)


class TendencyFixerConfig(abc.ABC):
  """Configuration of a tendency fixer."""

  @property
  @abc.abstractmethod
  def adjusted_prognostics(self) -> frozenset[str]:
    """Names of the prognostics whose tendencies the fixer changes."""

  @abc.abstractmethod
  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the fixer reads."""

  @abc.abstractmethod
  def build(self, parts: features_lib.FeatureParts) -> TendencyFixer:
    """Builds the fixer from parts of the model."""


TENDENCY_FIXERS: registry.Registry[TendencyFixerConfig] = registry.Registry(
    'Tendency fixer'
)


@TENDENCY_FIXERS.register('temperature_energy_balance')
@dataclasses.dataclass
class TemperatureEnergyBalanceConfig(TendencyFixerConfig):
  """Removes the energy imbalance of each column by heating it uniformly.

  Adds a temperature tendency, uniform in the vertical, whose column energy
  rate (heat capacity times the tendency, integrated over pressure and
  divided by gravity) equals the `imbalance` of an `energy_residuals`
  tendency diagnostic, see `TemperatureAdjustmentForEnergyBalance` of
  `terrax.atmosphere.fixers`. The dynamical core must not also hold the
  global mean of `temperature` fixed, see `DycoreConfig.conserve_global_mean`.

  Parameters:
    diagnostic: Name of the model's `energy_residuals` tendency diagnostic,
      whose imbalance is removed. A model has at most one, since its value
      is shared by the name `imbalance`.
  """

  diagnostic: str

  @property
  def adjusted_prognostics(self) -> frozenset[str]:
    return frozenset({'temperature'})

  def check(self, summary):
    found = summary.tendency_diagnostic_types.get(self.diagnostic)
    expected = tendency_diagnostics_lib.ENERGY_RESIDUALS
    if found != expected:
      raise ValueError(
          'Temperature energy balance reads tendency diagnostic'
          f' {self.diagnostic!r}, which must be of type {expected!r}; the'
          ' tendency diagnostics are'
          f' {dict(summary.tendency_diagnostic_types)}.'
      )

  def build(self, parts):
    return TendencyFixer(
        fixer=atm_fixers.TemperatureAdjustmentForEnergyBalance(
            ylm_map=parts.grids.model,
            levels=parts.grids.levels,
            sim_units=parts.sim_units,
            imbalance_diagnostic_key=tendency_diagnostics_lib.IMBALANCE_KEY,
        )
    )


@dataclasses.dataclass
class TendencyFixerSelector:
  """A tendency fixer chosen by type name.

  Parameters:
    type: Registered tendency fixer type.
    config: Parameters of the tendency fixer type.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    self._fixer = TENDENCY_FIXERS.from_dict(self.type, self.config)

  @property
  def adjusted_prognostics(self) -> frozenset[str]:
    """Names of the prognostics whose tendencies the fixer changes."""
    return self._fixer.adjusted_prognostics

  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the fixer reads."""
    self._fixer.check(summary)

  def build(self, parts: features_lib.FeatureParts) -> TendencyFixer:
    """Builds the fixer from parts of the model."""
    return self._fixer.build(parts)


@final
class StateFixer(nnx.Module):
  """Adjusts the state at the end of a physics step.

  `diagnose_start` computes values from the prognostics at the start of the
  step, such as column dry air mass, and `fixer` adjusts the state at the end
  of the step to agree with them. `diagnose_start` may call an operator, such
  as one predicting energy fluxes, so it is called with the forcings and the
  shared values of the step, those of every tendency diagnostic included. It
  must hold no random processes, since it carries no context between steps.
  """

  def __init__(
      self,
      *,
      diagnose_start: nnx.Module,
      fixer: atm_fixers.FixerModule,
  ):
    """Initializes the fixer.

    Args:
      diagnose_start: Maps prognostics at the start of a step to the values
        `fixer` reads, keyed as in its `diagnostics_query`. It is called as
        `diagnose_start(start)`, with the forcings and shared values of the
        step as dynamic inputs, and must have no random processes.
      fixer: Adjusts the state at the end of a step given those values.
    """
    self.diagnose_start = nnx_adapter.NnxAdapter(diagnose_start)
    if self.diagnose_start.has_random_processes:
      raise ValueError(
          f'{type(diagnose_start).__name__} of a state fixer has random'
          ' processes, which it cannot advance; share them with'
          ' shared_randomness instead.'
      )
    self.fixer = fixer

  def __call__(
      self,
      start: State,
      end: State,
      forcings: nnx_adapter.Forcings,
      shared: State,
  ) -> State:
    """Returns `end` adjusted.

    Args:
      start: Prognostics at the start of the step, including `time`.
      end: Nondimensional prognostics at the end of the step on the model
        grid, excluding `time`.
      forcings: Dynamic inputs covering the step.
      shared: Shared values of the step, including those of every tendency
        diagnostic.

    Returns:
      The adjusted `end`.
    """
    values, _ = self.diagnose_start.apply(
        self.diagnose_start.init_context(None),
        shared_values_lib.with_shared_values(forcings, shared),
        lambda m: m(start),
    )
    return self.fixer(values, end)


class StateFixerConfig(abc.ABC):
  """Configuration of a state fixer."""

  @property
  @abc.abstractmethod
  def adjusted_prognostics(self) -> frozenset[str]:
    """Names of the prognostics the fixer changes."""

  @abc.abstractmethod
  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the fixer reads."""

  @abc.abstractmethod
  def build(
      self,
      parts: features_lib.FeatureParts,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> StateFixer:
    """Builds the fixer.

    Args:
      parts: Parts that the features of the model are built from.
      operators: Observation operators of the model, by key.
    """


STATE_FIXERS: registry.Registry[StateFixerConfig] = registry.Registry(
    'State fixer'
)


def _terrax_dry_air_mass_fixer(
    ylm_map: spherical_harmonics.FixedYlmMapping,
    levels: coordinates.SigmaLevels | coordinates.HybridLevels,
    sim_units: units.SimUnits,
    moisture_species: tuple[str, ...],
) -> atm_fixers.GlobalDryAirMassFixer:
  """terrax's dry air mass fixer, excluding `moisture_species` from dry air."""
  fixer = atm_fixers.GlobalDryAirMassFixer(ylm_map, levels, sim_units)
  # TODO: remove this replacement and pass `moisture_species` to
  # `GlobalDryAirMassFixer` once https://github.com/neuralgcm/terrax/pull/216
  # is merged and the terrax submodule is updated to include it. Until then
  # the fixer always excludes specific humidity, cloud ice and cloud liquid
  # water, and raises a KeyError on a model without all three, so its
  # extractor is replaced by one with the model's moisture species. Patching
  # a terrax module's attribute (or subclassing it, which CLAUDE.md otherwise
  # discourages) was explicitly accepted as a stopgap until then.
  fixer.extract_column_dry_air_mass = atm_diagnostics.ExtractColumnDryAirMass(
      ylm_map, levels, sim_units, moisture_species=moisture_species
  )
  return fixer


@STATE_FIXERS.register('global_dry_air_mass')
@dataclasses.dataclass
class GlobalDryAirMassConfig(StateFixerConfig):
  """Restores the global dry air mass of the start of every physics step.

  Surface pressure is scaled by the same factor everywhere. The mass of every
  tracer of the model is excluded from dry air, so the tracers should be
  moisture species. The dynamical core must not also hold the global mean of
  `log_surface_pressure` fixed, see `DycoreConfig.conserve_global_mean`.
  """

  @property
  def adjusted_prognostics(self) -> frozenset[str]:
    return frozenset({'log_surface_pressure'})

  def check(self, summary):
    del summary  # Reads only the prognostics.

  def build(
      self,
      parts: features_lib.FeatureParts,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> StateFixer:
    del operators  # unused
    args = (parts.grids.model, parts.grids.levels, parts.sim_units)
    return StateFixer(
        diagnose_start=atm_diagnostics.ExtractColumnDryAirMass(
            *args, moisture_species=parts.tracers
        ),
        fixer=_terrax_dry_air_mass_fixer(*args, parts.tracers),
    )


_ONE_HOUR = np.timedelta64(1, 'h')


@STATE_FIXERS.register('global_energy')
@dataclasses.dataclass
class GlobalEnergyConfig(StateFixerConfig):
  """Restores the global energy budget of every physics step.

  At the start of a step, the column energy of the prognostics plus the net
  energy flux into each column over the step, top of atmosphere minus
  surface, gives the column energy budget, see `ExtractColumnEnergyBudget` of
  `terrax.atmosphere.diagnostics`. After the dynamical core, temperature is
  shifted by the same amount everywhere so that the global integral of
  column energy equals that of the budget, see `GlobalEnergyFixer` of
  `terrax.atmosphere.fixers`.

  The fluxes are predicted by an operator from the prognostics at the start
  of the step, see `tendency_diagnostics.energy_flux_names` for their names,
  in the units `energy_residuals` reads: radiative, sensible and latent heat
  fluxes and snowfall accumulated over one hour, and evaporation as a rate.
  The budget adds the accumulations unscaled, so the physics timestep must be
  one hour. The dynamical core must not also hold the global mean of
  `temperature` fixed, see `DycoreConfig.conserve_global_mean`. State fixers
  run in order, so this fixer should come after any that change surface
  pressure, such as `global_dry_air_mass`, which would otherwise change
  global energy again.

  The operator reads the shared values of the step, those of every tendency
  diagnostic of the step included. The reference model computes the budget
  before its tendency diagnostics, so an operator reading them, such as a
  surface operator constraining the water budget by
  `precipitation_plus_evaporation_rate`, sees values of the previous step
  there. Only `mean_evaporation_rate`, read with
  `use_evaporation_for_latent_heat`, can depend on that.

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

  @property
  def adjusted_prognostics(self) -> frozenset[str]:
    return frozenset({'temperature'})

  def check(self, summary):
    if summary.physics_timestep != _ONE_HOUR:
      raise ValueError(
          'Global energy fixer reads energy fluxes accumulated over one hour'
          ' as the flux of one physics step, so the physics timestep must be'
          f' 1 hour, got {summary.physics_timestep}.'
      )
    tendency_diagnostics_lib.check_energy_fluxes(
        'Global energy fixer',
        self.operator,
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
        summary,
    )

  def build(self, parts, operators):
    # `check` rejects an unknown operator in a config; this guards components
    # built otherwise, as in tests.
    if self.operator not in operators:
      raise ValueError(
          f'Global energy fixer reads operator {self.operator!r}, available:'
          f' {sorted(operators)}.'
      )
    names = tendency_diagnostics_lib.energy_flux_names(
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
    )
    args = (
        parts.grids.model,
        parts.grids.levels,
        parts.sim_units,
        parts.orography.model,
    )
    return StateFixer(
        diagnose_start=atm_diagnostics.ExtractColumnEnergyBudget(
            *args,
            observation_operator=operators[self.operator],
            energy_fluxes_query={k: parts.grid for k in names},
            dt=parts.physics_timestep,
            use_evaporation_for_latent_heat=(
                self.use_evaporation_for_latent_heat
            ),
            use_liquid_ice_moist_static_energy=(
                self.use_liquid_ice_moist_static_energy
            ),
        ),
        fixer=atm_fixers.GlobalEnergyFixer(
            *args,
            use_liquid_ice_moist_static_energy=(
                self.use_liquid_ice_moist_static_energy
            ),
        ),
    )


@dataclasses.dataclass
class StateFixerSelector:
  """A state fixer chosen by type name.

  Parameters:
    type: Registered state fixer type.
    config: Parameters of the state fixer type.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    self._fixer = STATE_FIXERS.from_dict(self.type, self.config)

  @property
  def adjusted_prognostics(self) -> frozenset[str]:
    """Names of the prognostics the fixer changes."""
    return self._fixer.adjusted_prognostics

  def check(self, summary: model_summary.ModelSummary) -> None:
    """Raises if the model config lacks a component the fixer reads."""
    self._fixer.check(summary)

  def build(
      self,
      parts: features_lib.FeatureParts,
      operators: Mapping[str, typing.ObservationOperator],
  ) -> StateFixer:
    """Builds the fixer from parts of the model and its operators."""
    return self._fixer.build(parts, operators)
