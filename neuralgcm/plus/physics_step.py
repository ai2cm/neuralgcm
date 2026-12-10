"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import nnx_adapter
import numpy as np

State = dict[str, cx.Field]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhysicsStepContext:
  """Auxiliary state of a `PhysicsStep`, opaque outside of it."""

  learned_physics: nnx_adapter.NnxContext
  tendency_diagnostics: dict[str, nnx_adapter.NnxContext]


def check_coordinates(
    fields: State, expected: Mapping[str, cx.Coordinate], description: str
):
  """Raises if `fields` differ from `expected` coordinates of common keys."""
  for k, v in fields.items():
    if k in expected and v.coordinate != expected[k]:
      raise ValueError(
          f'{description} {k!r} has coordinate {v.coordinate}, '
          f'expected {expected[k]}.'
      )


@final
class PhysicsStep(nnx.Module):
  """Advances prognostics by one physics timestep.

  A step computes tendencies of every prognostic with `learned_physics`,
  updates the tendency diagnostics, integrates the tendencies with the
  dynamical core, advances `time`, advances diagnostic clocks and finally
  advances random processes, which therefore take one value per physics step.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx_adapter.NnxAdapter,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, nnx_adapter.NnxAdapter],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostic modules called with the tendencies and
        `prognostics=` the prognostics at the start of the step, in order.
    """
    for name, diagnostic in tendency_diagnostics.items():
      if diagnostic.has_random_processes:
        raise ValueError(f'Tendency diagnostic {name!r} has random processes.')
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))
    nnx_adapter.check_no_shared_state(self.adapters())

  def adapters(self) -> list[nnx_adapter.NnxAdapter]:
    """Returns the adapters of every wrapped component of the step."""
    return [self.learned_physics, *self.tendency_diagnostics.values()]

  def init_context(self, rng: cx.Field | None) -> PhysicsStepContext:
    """Returns the initial context, sampling random processes from `rng`."""
    return PhysicsStepContext(
        learned_physics=self.learned_physics.init_context(rng),
        tendency_diagnostics={
            k: d.init_context(None)
            for k, d in self.tendency_diagnostics.items()
        },
    )

  def __call__(
      self,
      prognostics: State,
      context: PhysicsStepContext,
      forcings: nnx_adapter.Forcings,
  ) -> tuple[State, PhysicsStepContext]:
    """Returns prognostics and context advanced by one physics step."""
    tendencies, physics_context = self.learned_physics.apply(
        context.learned_physics, forcings, lambda m: m(prognostics)
    )
    expected_keys = set(prognostics) - {'time'}
    if set(tendencies) != expected_keys:
      raise ValueError(
          'learned physics must return tendencies of every prognostic'
          f' {sorted(expected_keys)}, got {sorted(tendencies)}.'
      )
    check_coordinates(
        tendencies,
        {k: v.coordinate for k, v in prognostics.items()},
        'Tendency of',
    )
    diagnostics_context = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      _, diagnostics_context[name] = diagnostic.apply(
          context.tendency_diagnostics[name],
          forcings,
          lambda m: m(tendencies, prognostics=prognostics),
      )

    state = {k: v for k, v in prognostics.items() if k != 'time'}
    state = self.dycore.step(state, tendencies)
    state['time'] = prognostics['time'] + self.timestep

    diagnostics_context = {
        k: self.tendency_diagnostics[k].advance_clocks(c, self.timestep)
        for k, c in diagnostics_context.items()
    }
    physics_context = self.learned_physics.advance(physics_context)
    return state, PhysicsStepContext(
        learned_physics=physics_context,
        tendency_diagnostics=diagnostics_context,
    )

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      values |= diagnostic.diagnostic_values(
          context.tendency_diagnostics[name]
      )
    return values
