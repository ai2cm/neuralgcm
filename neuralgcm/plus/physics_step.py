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
from terrax.core import module_utils
from terrax.core import random_processes
from terrax.core import typing

State = dict[str, cx.Field]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhysicsStepContext:
  """Auxiliary state of a `PhysicsStep`, opaque outside of it.

  Attributes:
    randomness: States of the random fields learned physics owns, in the
      order of `PhysicsStep.owned_randomness`.
    tendency_diagnostics: States of the tendency diagnostics, by name.
  """

  randomness: tuple[random_processes.VectorizedRandomFieldState, ...]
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


def _functional(
    diagnostic: diagnostics.DiagnosticModule, component: str
) -> diagnostics.FunctionalDiagnostic:
  """Returns `diagnostic` as a diagnostic whose state the caller holds.

  Tendency diagnostics are typed as modules, which the checks of the state
  they hold need, and Python has no type for a module that also implements a
  protocol. The isinstance check here stands in for that type, and lets a
  step raise when built rather than when first called.

  Args:
    diagnostic: A tendency diagnostic.
    component: Description of `diagnostic` used in errors.
  """
  if not isinstance(diagnostic, diagnostics.FunctionalDiagnostic):
    raise TypeError(
        f'{component} is a {type(diagnostic).__name__}, whose state the'
        ' physics step cannot hold. It must implement'
        ' `terrax.core.diagnostics.FunctionalDiagnostic`, as'
        ' `InstantDiagnostic` and `IntervalDiagnostic` do.'
    )
  return diagnostic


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
  given to the step, samples of the random fields learned physics owns, and
  for tendency diagnostics the values of the diagnostics updated earlier in
  the same step, in order. Learned physics therefore reads no value of a
  tendency diagnostic.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx.Module,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, diagnostics.DiagnosticModule],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, and named values to
        nondimensional tendencies of every prognostic other than `time`.
        Tendencies it returns for named values are dropped. It reads random
        fields of its own through `OwnedRandomnessFeatures` and holds no
        other state.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostic modules whose state is updated from the
        tendencies and `prognostics=` the prognostics at the start of the
        step with named values, in order. Each implements
        `terrax.core.diagnostics.FunctionalDiagnostic` and holds no state but
        its own.
    """
    owned = module_utils.retrieve_subclass_modules(
        learned_physics, shared_values_lib.OwnedRandomnessFeatures
    )
    names = [o.feature_name for o in owned]
    if duplicates := sorted({n for n in names if names.count(n) > 1}):
      raise ValueError(
          f'Learned physics owns several random fields named {duplicates}.'
      )
    shared_values_lib.check_holds_no_state(
        learned_physics,
        [
            *(o.random_process for o in owned),
            *shared_values_lib.named_value_modules(learned_physics),
        ],
        'Learned physics',
    )
    for name, diagnostic in tendency_diagnostics.items():
      component = f'Tendency diagnostic {name!r}'
      _functional(diagnostic, component)
      nested = module_utils.retrieve_subclass_modules(
          diagnostic, diagnostics.DiagnosticModule
      )
      if len(nested) != 1:
        raise ValueError(
            f'{component} holds {len(nested)} diagnostic modules. Only its'
            ' own state is held by the physics step, so it must be the only'
            ' diagnostic module.'
        )
      shared_values_lib.check_holds_no_state(
          diagnostic,
          shared_values_lib.named_value_modules(diagnostic),
          component,
          caller_held=typing.Diagnostic,
      )
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))

  def components(self) -> list[nnx.Module]:
    """Returns the components the step calls directly."""
    return [self.learned_physics, *self.tendency_diagnostics.values()]

  def _diagnostics(self) -> dict[str, diagnostics.FunctionalDiagnostic]:
    """Returns the tendency diagnostics, to call with their state."""
    return {
        k: _functional(d, f'Tendency diagnostic {k!r}')
        for k, d in self.tendency_diagnostics.items()
    }

  def owned_randomness(
      self,
  ) -> list[shared_values_lib.OwnedRandomnessFeatures]:
    """Returns the random fields of learned physics, in traversal order."""
    return module_utils.retrieve_subclass_modules(
        self.learned_physics, shared_values_lib.OwnedRandomnessFeatures
    )

  def init_context(self, rng: cx.Field | None) -> PhysicsStepContext:
    """Returns the initial context, sampling random processes from `rng`.

    Args:
      rng: Key split across the random fields of learned physics in traversal
        order, as `terrax.core.api.Model.initialize_random_processes` does.
        May be None if there are none.

    Returns:
      The initial context.
    """
    owned = self.owned_randomness()
    randomness = ()
    if owned:
      if rng is None:
        raise ValueError(
            'Learned physics has random processes and needs an rng to'
            ' initialize them.'
        )
      keys = cx.cmap(lambda k: tuple(jax.random.split(k, len(owned))))(rng)
      randomness = tuple(o.initial_state(k) for o, k in zip(owned, keys))
    return PhysicsStepContext(
        randomness=randomness,
        tendency_diagnostics={
            k: d.initial_state() for k, d in self._diagnostics().items()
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
    owned = self.owned_randomness()
    samples = {
        o.feature_name: o.value(state)
        for o, state in zip(owned, context.randomness, strict=True)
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
          f' {sorted(expected_keys)}, got {sorted(tendencies)}.'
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
    functional = self._diagnostics()
    for name, diagnostic in functional.items():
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
        k: functional[k].clock_advanced_state(s, clock_inputs)
        for k, s in diagnostic_states.items()
    }
    randomness = tuple(
        o.advanced_state(s)
        for o, s in zip(owned, context.randomness, strict=True)
    )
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
        [o.feature_name for o in self.owned_randomness()],
        'learned physics',
    )
    shared_values_lib.check_shared_keys(
        self.learned_physics, available | forcings, 'Learned physics'
    )
    functional = self._diagnostics()
    for name, diagnostic in self.tendency_diagnostics.items():
      shared_values_lib.check_shared_keys(
          diagnostic, available | forcings, f'Tendency diagnostic {name!r}'
      )
      values = functional[name].values_of_state(
          functional[name].initial_state()
      )
      shared_values_lib.check_disjoint_names(forcings, values, name)
      available = shared_values_lib.add_shared_names(available, values, name)
    return available

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self._diagnostics().items():
      values = shared_values_lib.merge_shared_values(
          values,
          diagnostic.values_of_state(context.tendency_diagnostics[name]),
          name,
      )
    return values
