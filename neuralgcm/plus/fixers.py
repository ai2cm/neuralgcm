"""Fixers that adjust the state at the end of every atmosphere step, by type.

A state fixer restores a global quantity of the prognostics, such as dry air
mass, that the step should conserve but does not exactly. It runs after the
dynamical core, on the model grid, and compares the state at the end of the
step with a value computed from the prognostics at its start.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, final

from flax import nnx
from neuralgcm.plus import build_context as build_context_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import registry
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import fixers as atm_fixers
from terrax.core import coordinates
from terrax.core import spherical_harmonics
from terrax.core import units

State = prognostics_lib.State


@final
class StateFixer(nnx.Module):
  """Adjusts the state at the end of an atmosphere step.

  `diagnose_start` computes values from the prognostics at the start of the
  step, such as column dry air mass, and `fixer` adjusts the state at the end
  of the step to agree with them.
  """

  def __init__(
      self,
      *,
      diagnose_start: Callable[[State], State],
      fixer: atm_fixers.FixerModule,
  ):
    """Initializes the fixer.

    Args:
      diagnose_start: Maps prognostics at the start of a step to the values
        `fixer` reads, keyed as in its `diagnostics_query`.
      fixer: Adjusts the state at the end of a step given those values.
    """
    self.diagnose_start = diagnose_start
    self.fixer = fixer

  def __call__(self, start: State, end: State) -> State:
    """Returns `end` adjusted.

    Args:
      start: Prognostics at the start of the step, including `time`.
      end: Nondimensional prognostics at the end of the step on the model
        grid, excluding `time`.

    Returns:
      The adjusted `end`.
    """
    return self.fixer(self.diagnose_start(start), end)


class StateFixerConfig(abc.ABC):
  """Configuration of a state fixer."""

  @property
  @abc.abstractmethod
  def adjusted_prognostics(self) -> frozenset[str]:
    """Names of the prognostics the fixer changes."""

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

  def build(
      self,
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> StateFixer:
    del operators  # unused
    args = (context.grids.model, context.grids.levels, context.sim_units)
    return StateFixer(
        diagnose_start=atm_diagnostics.ExtractColumnDryAirMass(
            *args, moisture_species=context.tracers
        ),
        fixer=_terrax_dry_air_mass_fixer(*args, context.tracers),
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

  def build(
      self,
      context: build_context_lib.BuildContext,
      operators: Mapping[str, operators_lib.Operator],
  ) -> StateFixer:
    return self._fixer.build(context, operators)
