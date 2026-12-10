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
from neuralgcm.plus import shared_values as shared_values_lib
import numpy as np

State = dict[str, cx.Field]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PhysicsStepContext:
  """Auxiliary state of a `PhysicsStep`, opaque outside of it."""

  learned_physics: nnx_adapter.NnxContext
  tendency_diagnostics: dict[str, nnx_adapter.NnxContext]
  shared_randomness: dict[str, nnx_adapter.NnxContext]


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


def with_shared_values(forcings: nnx_adapter.Forcings, values: State):
  """Returns `forcings` with `values` under the shared values key."""
  key = shared_values_lib.SHARED_VALUES_KEY
  if key in forcings:
    raise ValueError(f'Forcings key {key!r} is reserved for shared values.')
  return forcings | {key: values}


def _publish(shared: State, values: State, source: str) -> State:
  if duplicate := set(shared) & set(values):
    raise ValueError(
        f'Shared values {sorted(duplicate)} of {source!r} are already shared'
        ' by another random process or diagnostic.'
    )
  return shared | values


@final
class PhysicsStep(nnx.Module):
  """Advances prognostics by one physics timestep.

  A step computes tendencies of every prognostic with `learned_physics`,
  updates the tendency diagnostics, integrates the tendencies with the
  dynamical core, advances `time`, advances diagnostic clocks and finally
  advances random processes, which therefore take one value per physics step.

  Components read shared values, see `shared_values`: samples of the shared
  random processes, and values of the tendency diagnostics updated earlier in
  the same step, in order. Learned physics therefore reads only the samples.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx_adapter.NnxAdapter,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, nnx_adapter.NnxAdapter],
      shared_randomness: (
          Mapping[str, shared_values_lib.SharedRandomProcess] | None
      ) = None,
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostic modules called with the tendencies and
        `prognostics=` the prognostics at the start of the step, in order.
      shared_randomness: Random processes whose samples are shared values,
        keyed by the name of their sample.
    """
    for name, diagnostic in tendency_diagnostics.items():
      if diagnostic.has_random_processes:
        raise ValueError(f'Tendency diagnostic {name!r} has random processes.')
    shared_randomness = shared_randomness or {}
    nnx_adapter.check_no_shared_state([
        learned_physics,
        *tendency_diagnostics.values(),
        *(p.process for p in shared_randomness.values()),
    ])
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))
    self.shared_randomness = nnx.data(dict(shared_randomness))

  def init_context(self, rng: cx.Field) -> PhysicsStepContext:
    """Returns the initial context, sampling random processes from `rng`.

    Args:
      rng: Key for random processes. It is split into keys for learned physics
        and for the shared random processes, and the latter is split again
        across shared random processes in order.

    Returns:
      The initial context.
    """
    split_two = lambda k: tuple(jax.random.split(k, 2))
    physics_rng, shared_rng = cx.cmap(split_two)(rng)
    shared = self.shared_randomness
    split_shared = lambda k: tuple(jax.random.split(k, len(shared)))
    shared_rngs = cx.cmap(split_shared)(shared_rng) if shared else ()
    return PhysicsStepContext(
        learned_physics=self.learned_physics.init_context(physics_rng),
        tendency_diagnostics={
            k: d.init_context(None)
            for k, d in self.tendency_diagnostics.items()
        },
        shared_randomness={
            k: p.init_context(key)
            for (k, p), key in zip(shared.items(), shared_rngs)
        },
    )

  def _random_samples(self, context: PhysicsStepContext) -> State:
    return {
        k: p.value(context.shared_randomness[k])
        for k, p in self.shared_randomness.items()
    }

  def __call__(
      self,
      prognostics: State,
      context: PhysicsStepContext,
      forcings: nnx_adapter.Forcings,
  ) -> tuple[State, PhysicsStepContext]:
    """Returns prognostics and context advanced by one physics step."""
    shared = self._random_samples(context)
    tendencies, physics_context = self.learned_physics.apply(
        context.learned_physics,
        with_shared_values(forcings, shared),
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
          with_shared_values(forcings, shared),
          lambda m: m(tendencies, prognostics=prognostics),
      )
      values = diagnostic.diagnostic_values(diagnostics_context[name])
      shared = _publish(shared, values, name)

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
        shared_randomness={
            k: p.advance(context.shared_randomness[k])
            for k, p in self.shared_randomness.items()
        },
    )

  def diagnostic_values(self, context: PhysicsStepContext) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for name, diagnostic in self.tendency_diagnostics.items():
      values = _publish(
          values,
          diagnostic.diagnostic_values(context.tendency_diagnostics[name]),
          name,
      )
    return values

  def shared_values(self, context: PhysicsStepContext) -> State:
    """Returns the shared values of `context`.

    These are samples of the shared random processes and values of the
    tendency diagnostics as of the end of the last physics step.

    Args:
      context: Context of the physics step.

    Returns:
      Shared values keyed by name.
    """
    return _publish(
        self._random_samples(context),
        self.diagnostic_values(context),
        'tendency diagnostics',
    )
