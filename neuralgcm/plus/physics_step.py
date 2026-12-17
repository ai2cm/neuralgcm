"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import shared_values as shared_values_lib
import numpy as np
from terrax.core import diagnostics
from terrax.core import random_processes
from terrax.core import typing

State = dict[str, cx.Field]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhysicsStepContext:
  """Auxiliary state of a `PhysicsStep`, opaque outside of it.

  Attributes:
    randomness: States of the random processes of the step, by name.
    tendency_diagnostics: States of the tendency diagnostics, by name.
  """

  randomness: dict[str, random_processes.VectorizedRandomFieldState]
  tendency_diagnostics: dict[str, typing.Pytree]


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

  The step holds the state of its components in its context and calls them
  directly, passing the named values they read in their inputs (see
  GLOSSARY.md): forcings at the time of the prognostics, the shared values
  given to the step, for learned physics the samples of the step's random
  processes, and for tendency diagnostics the values of the diagnostics
  updated earlier in the same step, in order. Learned physics therefore reads
  no value of a tendency diagnostic.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx.Module,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, diagnostics.FunctionalDiagnostic],
      randomness: Mapping[str, shared_values_lib.SharedRandomProcess],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, and named values to
        nondimensional tendencies of every prognostic other than `time`.
        Tendencies it returns for named values are dropped. It holds no state.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostics whose state is updated from the
        tendencies and `prognostics=` the prognostics at the start of the
        step with named values, in order. They hold no state.
      randomness: Random processes only learned physics reads, by the name of
        their sample.
    """
    shared_values_lib.check_holds_no_state(learned_physics, 'Learned physics')
    for name, diagnostic in tendency_diagnostics.items():
      shared_values_lib.check_holds_no_state(
          diagnostic, f'Tendency diagnostic {name!r}'
      )
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))
    self.randomness = nnx.data(dict(randomness))

  def components(self) -> list[nnx.Module]:
    """Returns the components the step calls directly."""
    return [self.learned_physics, *self.tendency_diagnostics.values()]

  def init_context(self, rng: cx.Field | None) -> PhysicsStepContext:
    """Returns the initial context, sampling random processes from `rng`.

    Args:
      rng: Key split across the random processes of the step in order, as
        `terrax.core.api.Model.initialize_random_processes` does. May be None
        if there are none.

    Returns:
      The initial context.
    """
    randomness = {}
    if self.randomness:
      if rng is None:
        raise ValueError(
            'The physics step has random processes and needs an rng to'
            ' initialize them.'
        )
      n = len(self.randomness)
      keys = cx.cmap(lambda k: tuple(jax.random.split(k, n)))(rng)
      randomness = {
          name: process.initial_state(key)
          for (name, process), key in zip(self.randomness.items(), keys)
      }
    return PhysicsStepContext(
        randomness=randomness,
        tendency_diagnostics={
            k: d.initial_state() for k, d in self.tendency_diagnostics.items()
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
    named = shared_values_lib.merge_shared_values(
        shared,
        shared_values_lib.forcing_values(
            self.components(), forcings, prognostics['time']
        ),
        'forcings',
    )
    samples = {
        k: process.value(context.randomness[k])
        for k, process in self.randomness.items()
    }
    physics_named = shared_values_lib.merge_shared_values(
        named, samples, 'learned physics'
    )
    shared_values_lib.check_not_prognostics(prognostics, physics_named)
    tendencies = self.learned_physics(prognostics | physics_named)
    expected_keys = set(prognostics) - {'time'}
    if (
        not expected_keys
        <= set(tendencies)
        <= expected_keys | set(physics_named)
    ):
      raise ValueError(
          'learned physics must return tendencies of every prognostic'
          f' {sorted(expected_keys)}, and of no other variable than the named'
          f' values {sorted(physics_named)}, got {sorted(tendencies)}.'
      )
    # Learned physics may return a tendency for each of its inputs, such as
    # the zero tendency `ModalParameterization` fills in for a named value.
    tendencies = {k: tendencies[k] for k in prognostics if k != 'time'}
    check_coordinates(
        tendencies,
        {k: v.coordinate for k, v in prognostics.items()},
        'Tendency of',
    )
    diagnostic_states = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      diagnostic_states[name] = diagnostic.updated_state(
          context.tendency_diagnostics[name],
          tendencies,
          prognostics=prognostics | named,
      )
      values = diagnostic.values_of_state(diagnostic_states[name])
      shared_values_lib.check_not_prognostics(prognostics, values)
      named = shared_values_lib.merge_shared_values(named, values, name)

    state = {k: v for k, v in prognostics.items() if k != 'time'}
    state = self.dycore.step(state, tendencies)
    state['time'] = prognostics['time'] + self.timestep

    clock_inputs = {'timedelta': jdt.to_timedelta(self.timestep)}
    diagnostic_states = {
        k: self.tendency_diagnostics[k].clock_advanced_state(s, clock_inputs)
        for k, s in diagnostic_states.items()
    }
    randomness = {
        k: process.advanced_state(context.randomness[k])
        for k, process in self.randomness.items()
    }
    return state, PhysicsStepContext(
        randomness=randomness, tendency_diagnostics=diagnostic_states
    )

  def check_shared_keys(self, given: Collection[str]) -> set[str]:
    """Raises if a component reads named values not available to it.

    Also raises if two named values of the step have the same name.

    Args:
      given: Names of the shared values given to the step.

    Returns:
      Names of the shared values given and of the tendency diagnostics' values.
    """
    available = set(given)
    forcings = shared_values_lib.forcing_names(self.components())
    shared_values_lib.check_disjoint_names(available, forcings, 'forcings')
    shared_values_lib.check_disjoint_names(
        available | forcings,
        self.randomness,
        'learned physics',
    )
    shared_values_lib.check_shared_keys(
        self.learned_physics,
        available | forcings | set(self.randomness),
        'Learned physics',
    )
    for name, diagnostic in self.tendency_diagnostics.items():
      shared_values_lib.check_shared_keys(
          diagnostic, available | forcings, f'Tendency diagnostic {name!r}'
      )
      values = diagnostic.values_of_state(diagnostic.initial_state())
      shared_values_lib.check_disjoint_names(available | forcings, values, name)
      available |= set(values)
    return available

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      values = shared_values_lib.merge_shared_values(
          values,
          diagnostic.values_of_state(context.tendency_diagnostics[name]),
          name,
      )
    return values
