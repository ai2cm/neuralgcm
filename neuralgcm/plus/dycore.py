"""Dynamical cores that advance a model state with fixed tendencies."""

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
import dataclasses
from typing import Literal, final

import coordax as cx
from flax import nnx
from neuralgcm.base import stepping
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import equations as atm_equations
from terrax.core import equations
from terrax.core import interpolators
from terrax.core import orographies
from terrax.core import spatial_filters
from terrax.core import spherical_harmonics
from terrax.core import step_filters
from terrax.core import time_integrators
from terrax.core import units

State = dict[str, cx.Field]

# Builds a single-step integrator for `equation` with nondimensional step `dt`.
# An integrator is bound to an equation, and the equation includes tendencies
# that change every atmosphere step, so dynamical cores hold a factory rather than
# an integrator.
IntegratorFactory = Callable[
    [time_integrators.ImplicitExplicitODE, float],
    time_integrators.DinosaurIntegrator,
]


class DynamicalCore(nnx.Module, abc.ABC):
  """Advances a model state by one physics timestep with fixed tendencies."""

  @abc.abstractmethod
  def step(self, state: State, tendencies: State) -> State:
    """Returns `state` advanced by one physics timestep.

    Args:
      state: Nondimensional prognostic fields on the model grid, excluding
        `time`.
      tendencies: Nondimensional tendencies of every field in `state`, on the
        same coordinates, held fixed over the step.

    Returns:
      The advanced state, on the same coordinates as `state`.
    """


@final
class SpectralDycore(DynamicalCore):
  """Eulerian spectral dynamical core, optionally on its own grid.

  When `to_dycore` and `to_model` regridders are given, the state and
  tendencies are regridded to the dynamical core grid before integration and
  the result is regridded back to the model grid afterwards.
  """

  def __init__(
      self,
      *,
      equation: time_integrators.ImplicitExplicitODE,
      integrator_factory: IntegratorFactory,
      dt: float,
      substeps: int,
      modal_filter: spatial_filters.ModalSpatialFilter,
      step_filter: step_filters.StepFilter,
      to_dycore: interpolators.SpectralRegridder | None = None,
      to_model: interpolators.SpectralRegridder | None = None,
  ):
    """Initializes the dynamical core.

    Args:
      equation: Dynamics equation on the dynamical core grid.
      integrator_factory: Builds an integrator for an equation and step.
      dt: Nondimensional time step of one dynamical core step.
      substeps: Number of dynamical core steps per physics timestep.
      modal_filter: Filter applied after every dynamical core step.
      step_filter: Filter applied to every dynamical core step, before
        `modal_filter`.
      to_dycore: Regridder from model to dynamical core spectral grid.
      to_model: Regridder from dynamical core to model spectral grid.
    """
    if (to_dycore is None) != (to_model is None):
      raise ValueError('to_dycore and to_model must be given together.')
    self.equation = equation
    self.integrator_factory = integrator_factory
    self.dt = dt
    self.substeps = substeps
    self.modal_filter = modal_filter
    self.step_filter = step_filter
    self.to_dycore = to_dycore
    self.to_model = to_model

  def _integrate(self, state: State, tendencies: State) -> State:
    forcing = time_integrators.ExplicitODE.from_functions(
        lambda state: tendencies
    )
    # `ExplicitODE.from_functions` is inherited from dinosaur, whose annotation
    # returns dinosaur's `ExplicitODE` rather than terrax's, so the argument
    # does not type check although it is the type `compose_equations` expects.
    # The result is annotated as a union including explicit-only equations,
    # but composing with an `ImplicitExplicitODE` returns a `ComposedODE`.
    equation = equations.compose_equations((self.equation, forcing))  # pyrefly: ignore[bad-argument-type]
    integrator = self.integrator_factory(equation, self.dt)  # pyrefly: ignore[bad-argument-type]

    def dycore_step(integrator, x):
      x_next = integrator(x)
      x_next = self.step_filter(x, x_next)
      return self.modal_filter.filter_modal(x_next)

    return stepping.repeat_step(dycore_step, self.substeps)(integrator, state)

  def step(self, state: State, tendencies: State) -> State:
    if 'time' in state:
      raise ValueError('state passed to a dynamical core must exclude time.')
    if set(tendencies) != set(state):
      raise ValueError(
          f'tendencies keys {sorted(tendencies)} must match state keys'
          f' {sorted(state)}.'
      )
    if self.to_dycore is None or self.to_model is None:
      return self._integrate(state, tendencies)
    state = self._integrate(self.to_dycore(state), self.to_dycore(tendencies))
    return self.to_model(state)


@dataclasses.dataclass
class ModalFilterConfig:
  """Exponential spectral filter.

  Applied once per step of the component it belongs to: once per dycore step
  for the dycore's filters, and once per atmosphere step for learned physics.
  The damping per application is set from that step's duration.

  Parameters:
    timescale: E-folding timescale of the highest wavenumber, as a duration
      string parsed like timestep durations (e.g. '40min' or '40 minutes').
    order: Order of the filter; higher is sharper.
    cutoff: Fraction of the maximum wavenumber below which nothing is damped.
  """

  timescale: str
  order: int
  cutoff: float = 0.0

  def build(
      self,
      ylm_map: spherical_harmonics.FixedYlmMapping,
      dt: np.timedelta64,
      sim_units: units.SimUnits,
  ) -> spatial_filters.ExponentialModalFilter:
    return spatial_filters.ExponentialModalFilter.from_timescale(
        ylm_map=ylm_map,
        dt=dt,
        timescale=timesteps_lib.parse_duration(self.timescale),
        order=self.order,
        cutoff=self.cutoff,
        sim_units=sim_units,
    )


_INTEGRATOR_FACTORIES: dict[str, IntegratorFactory] = {
    'imex_rk3_sil': time_integrators.ImexRk3Sil,
}


# Keys of the state passed to `SpectralDycore.step`, besides tracers. These
# are the names step filters see, not the equation's internal names (such as
# `temperature_variation`).
_DYCORE_PROGNOSTICS = (
    'vorticity',
    'divergence',
    'temperature',
    'log_surface_pressure',
)


@dataclasses.dataclass
class DycoreConfig:
  """Configuration of an Eulerian spectral dynamical core.

  Parameters:
    filters: Spectral filters applied in order after every dynamical core
      step. Required, because a spectral dynamical core is usually unstable
      without one; give an empty list to integrate without filtering.
    conserve_global_mean: Prognostic variables whose global mean is held fixed
      by every dynamical core step, e.g. `log_surface_pressure`.
    integrator: Time integration scheme.
  """

  filters: list[ModalFilterConfig]
  conserve_global_mean: list[str] = dataclasses.field(default_factory=list)
  integrator: Literal['imex_rk3_sil'] = 'imex_rk3_sil'

  def __post_init__(self):
    if self.integrator not in _INTEGRATOR_FACTORIES:
      raise ValueError(
          f'Unknown integrator {self.integrator!r}, expected one of'
          f' {sorted(_INTEGRATOR_FACTORIES)}.'
      )

  def build(
      self,
      grids: grids_lib.ModelGrids,
      timesteps: timesteps_lib.ModelTimesteps,
      orography: orographies.ModalOrography,
      sim_units: units.SimUnits,
      tracer_names: Sequence[str],
  ) -> SpectralDycore:
    """Builds the dynamical core.

    Args:
      grids: Model grids; the dynamical core integrates on `grids.dycore`.
      timesteps: Model timesteps, which set the dynamical core step.
      orography: Orography on `grids.dycore`.
      sim_units: Units used for nondimensionalization.
      tracer_names: Names of tracers advected by the dynamics.

    Returns:
      The dynamical core.
    """
    if orography.ylm_map != grids.dycore:
      raise ValueError('orography must be defined on the dycore grid.')
    equation = atm_equations.PrimitiveEquations(
        ylm_map=grids.dycore,
        levels=grids.levels,
        sim_units=sim_units,
        reference_temperatures=atm_equations.get_reference_temperature(
            grids.levels
        ),
        orography_module=orography,
        tracer_names=tuple(tracer_names),
    )
    modal_filter = spatial_filters.SequentialModalFilter(
        [
            f.build(grids.dycore, timesteps.dycore_timestep, sim_units)
            for f in self.filters
        ],
        ylm_map=grids.dycore,
    )
    unknown = set(self.conserve_global_mean) - (
        set(_DYCORE_PROGNOSTICS) | set(tracer_names)
    )
    if unknown:
      raise ValueError(
          f'conserve_global_mean has unknown prognostics {sorted(unknown)},'
          f' expected names from {list(_DYCORE_PROGNOSTICS)} or tracers'
          f' {list(tracer_names)}.'
      )
    if self.conserve_global_mean:
      step_filter = step_filters.ModalFixedGlobalMeanFilter(
          ylm_grid=grids.dycore.ylm_grid,
          keys=tuple(self.conserve_global_mean),
      )
    else:
      step_filter = step_filters.NoFilter()
    return SpectralDycore(
        equation=equation,
        integrator_factory=_INTEGRATOR_FACTORIES[self.integrator],
        dt=timesteps.nondim_dycore_timestep(sim_units),
        substeps=timesteps.dycore_substeps,
        modal_filter=modal_filter,
        step_filter=step_filter,
        to_dycore=grids.to_dycore_regridder(),
        to_model=grids.to_model_regridder(),
    )
