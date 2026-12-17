"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import random_processes as random_processes_lib
import numpy as np
from terrax.core import contexts
from terrax.core import diagnostics
from terrax.core import functional_api
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing

State = dict[str, cx.Field]
Forcings = functional_api.DynamicInputs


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

  The step holds no state. It is passed the state of its components and calls
  them with `terrax.core.contexts.Inputs`, whose context has the values they
  read besides the prognostics: forcings at the time of the prognostics and the
  samples of shared random processes given to the step, for learned physics
  the samples of the step's own random processes, and for tendency
  diagnostics the values of the diagnostics updated earlier in the same step,
  in order. Learned physics therefore reads no value of a tendency diagnostic.
  """

  def __init__(
      self,
      *,
      learned_physics: transforms.TransformABC,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, diagnostics.FunctionalDiagnostic],
      randomness: Mapping[str, random_processes_lib.RandomProcess],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`. It holds no state.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostics whose state is updated from the
        tendencies and `prognostics=` the prognostics at the start of the
        step, in order. They hold no state, and no two have a value of the
        same name.
      randomness: Random processes only learned physics reads, by the name of
        their sample.
    """
    functional_api.check_holds_no_state(learned_physics, 'Learned physics')
    value_names: list[str] = []
    for name, diagnostic in tendency_diagnostics.items():
      functional_api.check_holds_no_state(
          diagnostic, f'Tendency diagnostic {name!r}'
      )
      value_names += diagnostic.values_of_state(diagnostic.initial_state())
    if duplicates := sorted(
        {k for k in value_names if value_names.count(k) > 1}
    ):
      raise ValueError(
          f'Tendency diagnostics have several values named {duplicates}.'
      )
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))
    self.randomness = nnx.data(dict(randomness))
    # Names in the order given, see `random_processes.in_order`.
    self._diagnostic_names = tuple(tendency_diagnostics)
    self._randomness_names = tuple(randomness)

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
    return PhysicsStepContext(
        randomness=random_processes_lib.initial_random_states(
            random_processes_lib.in_order(
                self.randomness, self._randomness_names
            ),
            rng,
        ),
        tendency_diagnostics={
            k: d.initial_state() for k, d in self.tendency_diagnostics.items()
        },
    )

  def __call__(
      self,
      prognostics: State,
      context: PhysicsStepContext,
      forcings: Forcings,
      shared_samples: State,
  ) -> tuple[State, PhysicsStepContext]:
    """Returns prognostics and context advanced by one physics step.

    Args:
      prognostics: Prognostics at the start of the step.
      context: Context at the start of the step.
      forcings: Dynamic inputs covering the step.
      shared_samples: Samples of the random processes shared with other
        components, at the start of the step, by name.

    Returns:
      Prognostics and context at the end of the step.
    """
    dynamic_inputs = functional_api.sliced_dynamic_inputs(
        self.components(), forcings, prognostics['time']
    )
    own_samples = {
        k: process.value(context.randomness[k])
        for k, process in self.randomness.items()
    }
    tendencies = self.learned_physics.call_with_inputs(
        contexts.Inputs(
            prognostics,
            contexts.Context(
                dynamic_inputs=dynamic_inputs,
                randomness=shared_samples | own_samples,
            ),
        )
    ).fields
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
    diagnostic_states = {}
    diagnostic_values: State = {}
    for name, diagnostic in random_processes_lib.in_order(
        self.tendency_diagnostics, self._diagnostic_names
    ).items():
      diagnostic_states[name] = diagnostic.updated_state(
          context.tendency_diagnostics[name],
          tendencies,
          prognostics=prognostics,
          context=contexts.Context(
              dynamic_inputs=dynamic_inputs,
              randomness=shared_samples,
              diagnostics=dict(diagnostic_values),
          ),
      )
      diagnostic_values |= diagnostic.values_of_state(diagnostic_states[name])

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

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      values |= diagnostic.values_of_state(context.tendency_diagnostics[name])
    return values
