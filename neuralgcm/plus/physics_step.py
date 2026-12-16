"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import fixers as fixers_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import shared_values as shared_values_lib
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
  updates the tendency diagnostics, applies the tendency fixers, integrates
  the tendencies with the dynamical core, applies the state fixers, advances
  `time`, advances diagnostic clocks and finally advances random processes,
  which therefore take one value per physics step. Tendency diagnostics see
  the tendencies before the tendency fixers adjust them.

  Components read shared values, see `shared_values`: those given to the step,
  and values of the tendency diagnostics updated earlier in the same step, in
  order. Learned physics therefore reads only the shared values given, and
  tendency and state fixers read the values of every tendency diagnostic.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx_adapter.NnxAdapter,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, nnx_adapter.NnxAdapter],
      tendency_fixers: Sequence[fixers_lib.TendencyFixer],
      state_fixers: Sequence[fixers_lib.StateFixer],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostic modules called with the tendencies and
        `prognostics=` the prognostics at the start of the step, in order.
      tendency_fixers: Adjust the tendencies after the tendency diagnostics,
        given their values and the prognostics at the start of the step, in
        order.
      state_fixers: Adjust the state after the dynamical core, on the model
        grid, given the prognostics at the start of the step and the shared
        values of the step, in order.
    """
    for name, diagnostic in tendency_diagnostics.items():
      if diagnostic.has_random_processes:
        raise ValueError(f'Tendency diagnostic {name!r} has random processes.')
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))
    self.tendency_fixers = nnx.data(list(tendency_fixers))
    self.state_fixers = nnx.data(list(state_fixers))
    nnx_adapter.check_no_shared_state(self.adapters())

  def adapters(self) -> list[nnx_adapter.NnxAdapter]:
    """Returns the adapters of every wrapped component of the step."""
    return [
        self.learned_physics,
        *self.tendency_diagnostics.values(),
        *(f.diagnose_start for f in self.state_fixers),
    ]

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
      shared: State,
  ) -> tuple[State, PhysicsStepContext]:
    """Returns prognostics and context advanced by one physics step.

    Args:
      prognostics: Prognostics at the start of the step.
      context: Context at the start of the step.
      forcings: Dynamic inputs covering the step.
      shared: Shared values at the start of the step, such as samples of
        random processes shared with other components.

    Returns:
      Prognostics and context at the end of the step.
    """
    tendencies, physics_context = self.learned_physics.apply(
        context.learned_physics,
        shared_values_lib.with_shared_values(forcings, shared),
        lambda m: m(prognostics),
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
          shared_values_lib.with_shared_values(forcings, shared),
          lambda m: m(tendencies, prognostics=prognostics),
      )
      values = diagnostic.diagnostic_values(diagnostics_context[name])
      shared = shared_values_lib.merge_shared_values(shared, values, name)
    for fixer in self.tendency_fixers:
      tendencies = fixer(tendencies, prognostics, shared)

    state = {k: v for k, v in prognostics.items() if k != 'time'}
    state = self.dycore.step(state, tendencies)
    for fixer in self.state_fixers:
      state = fixer(prognostics, state, forcings, shared)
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

  def check_shared_keys(self, given: Collection[str]) -> set[str]:
    """Raises if a component reads shared values not available to it.

    Args:
      given: Names of the shared values given to the step.

    Returns:
      Names of the shared values given and of the tendency diagnostics' values.
    """
    available = set(given)
    shared_values_lib.check_shared_keys(
        self.learned_physics.module, available, 'Learned physics'
    )
    for name, diagnostic in self.tendency_diagnostics.items():
      shared_values_lib.check_shared_keys(
          diagnostic.module, available, f'Tendency diagnostic {name!r}'
      )
      available = shared_values_lib.add_shared_names(
          available, diagnostic.diagnostic_value_names(), name
      )
    for i, fixer in enumerate(self.tendency_fixers):
      if missing := [k for k in fixer.shared_keys if k not in available]:
        raise ValueError(
            f'Tendency fixer {i} reads shared values {missing}, which no'
            f' tendency diagnostic computes, available: {sorted(available)}.'
        )
    for i, fixer in enumerate(self.state_fixers):
      shared_values_lib.check_shared_keys(
          fixer.diagnose_start.module, available, f'State fixer {i}'
      )
    return available

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      values = shared_values_lib.merge_shared_values(
          values,
          diagnostic.diagnostic_values(context.tendency_diagnostics[name]),
          name,
      )
    return values
