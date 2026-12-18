"""Fixers that adjust the tendencies or state of every atmosphere step, by type.

A tendency fixer adjusts the tendencies of learned physics before the
dynamical core, such as removing the energy imbalance of each column, from
values it computes from them and the prognostics at the start of the step. A
state fixer restores a global quantity of the prognostics, such as dry air
mass, that the step should conserve but does not exactly. It runs after the
dynamical core, on the model grid, and compares the state at the end of the
step with a value computed from the prognostics at its start.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, Protocol, final

import coordax as cx
from flax import nnx
from neuralgcm.plus import build_context as build_context_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import model_summary
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import registry
import numpy as np
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import fixers as atm_fixers
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import orographies
from terrax.core import spherical_harmonics
from terrax.core import units

State = prognostics_lib.State


IMBALANCE_KEY = 'imbalance'
_CLOUD_ICE = 'specific_cloud_ice_water_content'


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
  operators_lib.check_operator_variables(
      component,
      operator,
      energy_flux_names(
          use_evaporation_for_latent_heat, use_liquid_ice_moist_static_energy
      ),
      summary.operator_variables,
  )
  tracers = ['specific_humidity']
  if use_liquid_ice_moist_static_energy:
    tracers.append(_CLOUD_ICE)
  if missing := [k for k in tracers if k not in summary.tracers]:
    raise ValueError(
        f'{component} reads tracers {missing}, which are not among the'
        f' model tracers {list(summary.tracers)}.'
    )


@final
class EnergyImbalance(nnx.Module):
  """The energy imbalance of each column given the tendencies of a step.

  The net energy flux into each column, top of atmosphere minus surface, as
  an operator predicts it from the prognostics at the start of the step,
  less the rate of change of column energy implied by the tendencies, see
  `ExtractEnergyResiduals` of `terrax.atmosphere.diagnostics`.
  """

  def __init__(
      self,
      *,
      operator: operators_lib.Operator,
      grid: coordinates.LonLatGrid,
      ylm_map: spherical_harmonics.FixedYlmMapping,
      levels: coordinates.SigmaLevels | coordinates.HybridLevels,
      sim_units: units.SimUnits,
      model_orography: orographies.ModalOrography,
      use_evaporation_for_latent_heat: bool,
      use_liquid_ice_moist_static_energy: bool,
  ):
    """Initializes the imbalance.

    Args:
      operator: Predicts the energy fluxes, see `energy_flux_names`.
      grid: Grid of the fluxes and of the imbalance.
      ylm_map: Spherical harmonic mapping of the model grid.
      levels: Vertical levels of the model.
      sim_units: Simulation units.
      model_orography: Orography on the model grid.
      use_evaporation_for_latent_heat: See `energy_flux_names`.
      use_liquid_ice_moist_static_energy: See `energy_flux_names`.
    """
    self.operator = operator
    self.query: dict[str, cx.Coordinate] = {
        k: grid
        for k in energy_flux_names(
            use_evaporation_for_latent_heat, use_liquid_ice_moist_static_energy
        )
    }
    self.ylm_map = ylm_map
    self.levels = levels
    self.sim_units = sim_units
    self.model_orography = model_orography
    self.use_evaporation_for_latent_heat = use_evaporation_for_latent_heat
    self.use_liquid_ice_moist_static_energy = use_liquid_ice_moist_static_energy

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the operator reads."""
    return self.operator.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the operator reads."""
    return self.operator.random_fields

  def __call__(
      self,
      tendencies: State,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
      diagnostics: State,
  ) -> State:
    """Returns `imbalance` of each column, by name.

    Args:
      tendencies: Nondimensional tendencies of learned physics.
      prognostics: Prognostics at the start of the step, including `time`.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
      diagnostics: Diagnostic values the operator may read.
    """
    fluxes = self.operator.observe(
        prognostics, forcing_values, samples, diagnostics, self.query
    )
    # terrax's diagnostic calls a terrax operator with the prognostics alone,
    # so it is given the fluxes observed above.
    extract = atm_diagnostics.ExtractEnergyResiduals(
        ylm_map=self.ylm_map,
        levels=self.levels,
        sim_units=self.sim_units,
        model_orography=self.model_orography,
        observation_operator=observation_operators.DataObservationOperator(
            fluxes
        ),
        energy_fluxes_query=self.query,
        prognostics_arg_key='prognostics',
        use_evaporation_for_latent_heat=self.use_evaporation_for_latent_heat,
        use_liquid_ice_moist_static_energy=(
            self.use_liquid_ice_moist_static_energy
        ),
    )
    return extract(tendencies, prognostics=prognostics)


@final
class TendencyFixer(nnx.Module):
  """Adjusts the tendencies of an atmosphere step.

  `diagnose` computes values from the tendencies of learned physics and the
  prognostics and side inputs at the start of the step, such as the energy
  imbalance of each column, and `fixer` adjusts the tendencies given them.
  """

  def __init__(
      self,
      *,
      diagnose: EnergyImbalance,
      fixer: atm_fixers.FixerModule,
  ):
    """Initializes the fixer.

    Args:
      diagnose: Computes the values `fixer` reads, keyed as in its
        `diagnostics_query`.
      fixer: Adjusts tendencies given those values and `prognostics=` the
        prognostics at the start of the step.
    """
    self.diagnose = diagnose
    self.fixer = fixer

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the fixer reads."""
    return self.diagnose.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the fixer reads."""
    return self.diagnose.random_fields

  def __call__(
      self,
      tendencies: State,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
      diagnostics: State,
  ) -> State:
    """Returns `tendencies` adjusted.

    Args:
      tendencies: Nondimensional tendencies of learned physics.
      prognostics: Prognostics at the start of the step, including `time`.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
      diagnostics: Diagnostic values of the step so far, such as those of
        the water budget, which an operator may read.

    Returns:
      The adjusted tendencies.
    """
    values = self.diagnose(
        tendencies, prognostics, forcing_values, samples, diagnostics
    )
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
  def build(
      self,
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> TendencyFixer:
    """Builds the fixer.

    Args:
      context: What the components of the model are built from.
      operators: Observation operators of the model, by key.
    """


TENDENCY_FIXERS: registry.Registry[TendencyFixerConfig] = registry.Registry(
    'Tendency fixer'
)


@TENDENCY_FIXERS.register('temperature_energy_balance')
@dataclasses.dataclass
class TemperatureEnergyBalanceConfig(TendencyFixerConfig):
  """Removes the energy imbalance of each column by heating it uniformly.

  The imbalance is the net energy flux into each column, top of atmosphere
  minus surface, less the rate of change of column energy implied by the
  tendencies of learned physics, see `ExtractEnergyResiduals` of
  `terrax.atmosphere.diagnostics`. A temperature tendency, uniform in the
  vertical, is added whose column energy rate (heat capacity times the
  tendency, integrated over pressure and divided by gravity) equals it, see
  `TemperatureAdjustmentForEnergyBalance` of `terrax.atmosphere.fixers`.

  The fluxes are predicted by an operator from the prognostics at the start
  of the step, see `energy_flux_names` for their names. terrax reads
  radiative, sensible and latent heat fluxes and snowfall as accumulations
  over one hour (J m-2, and m of water for snowfall), the units of ERA5's
  hourly data, and evaporation as a rate. The operator reads the diagnostic
  values of the step's water budget, if any, which see the tendencies before
  the fixer. The dynamical core must not also hold the global mean of
  `temperature` fixed, see `DycoreConfig.conserve_global_mean`.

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
    check_energy_fluxes(
        'Temperature energy balance',
        self.operator,
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
        summary,
    )

  def build(self, context, operators):
    # `check` rejects an unknown operator in a config; this guards components
    # built otherwise, as in tests.
    if self.operator not in operators:
      raise ValueError(
          f'Temperature energy balance reads operator {self.operator!r},'
          f' available: {sorted(operators)}.'
      )
    return TendencyFixer(
        diagnose=EnergyImbalance(
            operator=operators[self.operator],
            grid=context.grid,
            ylm_map=context.grids.model,
            levels=context.grids.levels,
            sim_units=context.sim_units,
            model_orography=context.orography.model,
            use_evaporation_for_latent_heat=(
                self.use_evaporation_for_latent_heat
            ),
            use_liquid_ice_moist_static_energy=(
                self.use_liquid_ice_moist_static_energy
            ),
        ),
        fixer=atm_fixers.TemperatureAdjustmentForEnergyBalance(
            ylm_map=context.grids.model,
            levels=context.grids.levels,
            sim_units=context.sim_units,
            imbalance_diagnostic_key=IMBALANCE_KEY,
        ),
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

  def build(
      self,
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> TendencyFixer:
    """Builds the fixer from the build context and operators of the model."""
    return self._fixer.build(context, operators)


class StartDiagnostic(Protocol):
  """Computes the values a state fixer reads from the start of a step."""

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables read."""
    ...

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples are read."""
    ...

  def __call__(
      self,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
      diagnostics: State,
      /,
  ) -> State:
    """Returns the values, by name.

    Args:
      prognostics: Prognostics at the start of the step, including `time`.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
      diagnostics: Diagnostic values of the step, such as those of the water
        budget, which an operator may read.
    """
    ...


@final
class PrognosticsDiagnostic(nnx.Module):
  """A start diagnostic of the prognostics alone."""

  def __init__(self, extract: Callable[[State], State]):
    """Initializes the diagnostic.

    Args:
      extract: Maps the prognostics at the start of a step to the values.
    """
    self.extract = extract

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    return ()

  @property
  def random_fields(self) -> tuple[str, ...]:
    return ()

  def __call__(self, prognostics, forcing_values, samples, diagnostics):
    del forcing_values, samples, diagnostics  # Unused.
    return self.extract(prognostics)


@final
class ColumnEnergyBudget(nnx.Module):
  """Column energy at the start of a step plus the net energy flux over it.

  The column energy of the prognostics at the start of the step plus the net
  energy flux into each column, top of atmosphere minus surface, as an
  operator predicts it from the prognostics and side inputs at the start of
  the step, see `ExtractColumnEnergyBudget` of
  `terrax.atmosphere.diagnostics`.
  """

  def __init__(
      self,
      *,
      operator: operators_lib.Operator,
      grid: coordinates.LonLatGrid,
      ylm_map: spherical_harmonics.FixedYlmMapping,
      levels: coordinates.SigmaLevels | coordinates.HybridLevels,
      sim_units: units.SimUnits,
      model_orography: orographies.ModalOrography,
      timestep: np.timedelta64,
      use_evaporation_for_latent_heat: bool,
      use_liquid_ice_moist_static_energy: bool,
  ):
    """Initializes the budget.

    Args:
      operator: Predicts the energy fluxes, see `energy_flux_names`.
      grid: Grid of the fluxes and of the budget.
      ylm_map: Spherical harmonic mapping of the model grid.
      levels: Vertical levels of the model.
      sim_units: Simulation units.
      model_orography: Orography on the model grid.
      timestep: Duration of one step, over which evaporation, read as a
        rate, is accumulated.
      use_evaporation_for_latent_heat: See `energy_flux_names`.
      use_liquid_ice_moist_static_energy: See `energy_flux_names`.
    """
    self.operator = operator
    self.query: dict[str, cx.Coordinate] = {
        k: grid
        for k in energy_flux_names(
            use_evaporation_for_latent_heat, use_liquid_ice_moist_static_energy
        )
    }
    self.ylm_map = ylm_map
    self.levels = levels
    self.sim_units = sim_units
    self.model_orography = model_orography
    self.timestep = timestep
    self.use_evaporation_for_latent_heat = use_evaporation_for_latent_heat
    self.use_liquid_ice_moist_static_energy = use_liquid_ice_moist_static_energy

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the operator reads."""
    return self.operator.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the operator reads."""
    return self.operator.random_fields

  def __call__(self, prognostics, forcing_values, samples, diagnostics):
    """Returns `column_energy` and `column_energy_budget`, by name."""
    fluxes = self.operator.observe(
        prognostics, forcing_values, samples, diagnostics, self.query
    )
    # terrax's diagnostic calls a terrax operator with the prognostics alone,
    # so it is given the fluxes observed above.
    extract = atm_diagnostics.ExtractColumnEnergyBudget(
        self.ylm_map,
        self.levels,
        self.sim_units,
        self.model_orography,
        observation_operator=observation_operators.DataObservationOperator(
            fluxes
        ),
        energy_fluxes_query=self.query,
        dt=self.timestep,
        use_evaporation_for_latent_heat=self.use_evaporation_for_latent_heat,
        use_liquid_ice_moist_static_energy=(
            self.use_liquid_ice_moist_static_energy
        ),
    )
    return extract(prognostics)


@final
class StateFixer(nnx.Module):
  """Adjusts the state at the end of an atmosphere step.

  `diagnose_start` computes values from the prognostics and side inputs at
  the start of the step, such as column dry air mass, and `fixer` adjusts the
  state at the end of the step to agree with them.
  """

  def __init__(
      self,
      *,
      diagnose_start: StartDiagnostic,
      fixer: atm_fixers.FixerModule,
  ):
    """Initializes the fixer.

    Args:
      diagnose_start: Computes the values `fixer` reads, keyed as in its
        `diagnostics_query`, from the start of a step.
      fixer: Adjusts the state at the end of a step given those values.
    """
    self.diagnose_start = diagnose_start
    self.fixer = fixer

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the fixer reads."""
    return self.diagnose_start.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the fixer reads."""
    return self.diagnose_start.random_fields

  def __call__(
      self,
      start: State,
      end: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
      diagnostics: State,
  ) -> State:
    """Returns `end` adjusted.

    Args:
      start: Prognostics at the start of the step, including `time`.
      end: Nondimensional prognostics at the end of the step on the model
        grid, excluding `time`.
      forcing_values: Variables of `forcing_reads` at the start of the step.
      samples: Samples of `random_fields` at the start of the step.
      diagnostics: Diagnostic values of the step, such as those of the water
        budget, which an operator may read.

    Returns:
      The adjusted `end`.
    """
    values = self.diagnose_start(start, forcing_values, samples, diagnostics)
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
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> StateFixer:
    """Builds the fixer.

    Args:
      context: What the components of the model are built from.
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
  """Restores the global dry air mass of the start of every atmosphere step.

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
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> StateFixer:
    del operators  # unused
    args = (context.grids.model, context.grids.levels, context.sim_units)
    return StateFixer(
        diagnose_start=PrognosticsDiagnostic(
            atm_diagnostics.ExtractColumnDryAirMass(
                *args, moisture_species=context.tracers
            )
        ),
        fixer=_terrax_dry_air_mass_fixer(*args, context.tracers),
    )


_ONE_HOUR = np.timedelta64(1, 'h')


@STATE_FIXERS.register('global_energy')
@dataclasses.dataclass
class GlobalEnergyConfig(StateFixerConfig):
  """Restores the global energy budget of every atmosphere step.

  At the start of a step, the column energy of the prognostics plus the net
  energy flux into each column over the step, top of atmosphere minus
  surface, gives the column energy budget, see `ColumnEnergyBudget`. After
  the dynamical core, temperature is shifted by the same amount everywhere so
  that the global integral of column energy equals that of the budget, see
  `GlobalEnergyFixer` of `terrax.atmosphere.fixers`.

  The fluxes are predicted by an operator from the prognostics, forcings and
  random field samples at the start of the step, see `energy_flux_names` for
  their names, in the units `temperature_energy_balance` reads: radiative,
  sensible and latent heat fluxes and snowfall accumulated over one hour, and
  evaporation as a rate. The budget adds the accumulations unscaled, so the
  physics timestep must be one hour. The dynamical core must not also hold
  the global mean of `temperature` fixed, see
  `DycoreConfig.conserve_global_mean`. State fixers run in order, so this
  fixer should come after any that change surface pressure, such as
  `global_dry_air_mass`, which would otherwise change global energy again.

  The operator reads the water budget values of the step. The reference
  model computes the budget before its tendency diagnostics, so an operator
  reading them, such as a surface operator constraining the water budget by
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
          ' as the flux of one atmosphere step, so the physics timestep must'
          f' be 1 hour, got {summary.physics_timestep}.'
      )
    check_energy_fluxes(
        'Global energy fixer',
        self.operator,
        self.use_evaporation_for_latent_heat,
        self.use_liquid_ice_moist_static_energy,
        summary,
    )

  def build(self, context, operators):
    # `check` rejects an unknown operator in a config; this guards components
    # built otherwise, as in tests.
    if self.operator not in operators:
      raise ValueError(
          f'Global energy fixer reads operator {self.operator!r}, available:'
          f' {sorted(operators)}.'
      )
    args = (
        context.grids.model,
        context.grids.levels,
        context.sim_units,
        context.orography.model,
    )
    return StateFixer(
        diagnose_start=ColumnEnergyBudget(
            operator=operators[self.operator],
            grid=context.grid,
            ylm_map=context.grids.model,
            levels=context.grids.levels,
            sim_units=context.sim_units,
            model_orography=context.orography.model,
            timestep=context.physics_timestep,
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
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> StateFixer:
    """Builds the fixer from the build context and operators of the model."""
    return self._fixer.build(context, operators)
