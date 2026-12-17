"""Explicit simulation state of stateful nnx modules.

terrax modules keep state that evolves as a model runs (random process
samples, diagnostic accumulators) in nnx variables that they mutate in place,
and modules share state by holding the same module. A model whose steps are
functions of an explicit state runs such modules on a copy of itself: `bind`
merges the state into a copy, the stateful code runs on the copy, and
`state_after_call` reads the state back. The model itself is not mutated.
"""

from __future__ import annotations

from typing import TypeVar

import coordax as cx
from flax import nnx
import jax
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import normalizations
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing

M = TypeVar('M', bound=nnx.Module)
SimulationState = nnx.State
Forcings = dict[str, dict[str, cx.Field]]

# Variables carried in the explicit state: terrax's simulation state, which
# evolves as a model runs (prognostics, diagnostic accumulators, random process
# samples and coupling values).
_STATE = typing.SimulationVariable
# Variables held by the module rather than carried in its state.
_HELD = nnx.Not(_STATE)
# Held variables that no call may change: everything but dynamic inputs, which
# are set from forcings on a copy. This includes parameters, orography,
# transform parameters, normalization statistics and random process parameters,
# and any variable type terrax adds later.
_CONSTANT = nnx.All(_HELD, nnx.Not(typing.DynamicInput))
# Normalization statistics, constants except while `StreamNorm` modules with
# `update_stats` set collect them.
NORMALIZATION_STATISTICS = (
    normalizations.StreamingCounter,
    normalizations.StreamingValue,
)


def simulation_state(module: nnx.Module) -> SimulationState:
  """Returns the simulation state held by `module`, as arrays."""
  return nnx.as_pure(nnx.state(module, _STATE))


def bind(module: M, state: SimulationState) -> M:
  """Returns a copy of `module` holding `state`.

  The copy has its own variables, so calls that mutate it leave `module`
  unchanged.

  Args:
    module: Module to copy.
    state: Simulation state of `module`, as returned by `simulation_state` or
      `state_after_call`.
  """
  graphdef, held, _ = nnx.split(module, _HELD, ...)
  return nnx.merge(graphdef, held, state, copy=True)


def state_after_call(module: nnx.Module, bound: nnx.Module) -> SimulationState:
  """Returns the simulation state of `bound` after calls on it.

  Only simulation state and dynamic inputs may differ between `module` and
  its copy `bound`. Other variables are constants, read from `module` by the
  next `bind`, so a change to one would be lost; it raises here instead, when
  checkable. Only concrete (eager) values are checked: nnx transforms such as
  `nnx.remat` write every variable they are passed back as a new tracer when
  traced, so a traced value that is a new object need not have changed. Under
  jit, every value is a tracer, so changes to constants are dropped without an
  error.

  The exception is calibration: while a `StreamNorm` of `module` has
  `update_stats` set, as terrax's `CollectNormalizationStats` sets it, the
  normalization statistics of `bound` are written back to `module`.

  Args:
    module: Module that `bound` was copied from by `bind`.
    bound: The copy, after calls on it.
  """
  if _collects_statistics(module):
    # Before the check below, which raises if constants of the copy,
    # statistics among them, differ from the module's.
    nnx.update(module, nnx.state(bound, NORMALIZATION_STATISTICS))
  expected = jax.tree_util.tree_leaves_with_path(nnx.state(module, _CONSTANT))
  actual = jax.tree.leaves(nnx.state(bound, _CONSTANT))
  for (path, b), a in zip(expected, actual, strict=True):
    # Tracers are told apart to skip values that cannot be compared, see the
    # docstring; this is not a dispatch on the type of a module or config.
    if a is not b and not isinstance(a, jax.core.Tracer):
      raise ValueError(
          f'{type(module).__name__} changed {_format_path(path)!r} during a'
          ' call. Only simulation state'
          ' (`terrax.core.typing.SimulationVariable`) and dynamic inputs may'
          ' change; other variables are constants.'
      )
  return simulation_state(bound)


def _collects_statistics(module: nnx.Module) -> bool:
  """Returns whether a `StreamNorm` of `module` collects statistics."""
  return any(
      norm.update_stats
      for norm in module_utils.retrieve_subclass_modules(
          module, transforms.StreamNorm
      )
  )


def update_dynamic_inputs(module: object, forcings: Forcings) -> None:
  """Sets every dynamic input module of `module` from `forcings`.

  Args:
    module: Module, or other node of an nnx graph such as an observation
      operator typed by its protocol, whose submodules to set.
    forcings: Datasets of dynamic inputs.
  """
  for dynamic_input in module_utils.retrieve_subclass_modules(
      module, dynamic_io.DynamicInputModule
  ):
    dynamic_input.update_dynamic_inputs(forcings)


def sample_random_processes(
    module: object, rng: cx.Field, sampled: set[int]
) -> None:
  """Samples the random processes of `module` not sampled before.

  `rng` is split across the processes sampled, in module traversal order, as
  `terrax.core.api.Model.initialize_random_processes` does.

  Args:
    module: Module, or other node of an nnx graph, whose random processes to
      sample.
    rng: Key for the random processes.
    sampled: Identities of the processes sampled before, which are skipped.
      Those sampled here are added, so that a process held by several modules
      is sampled once, with the key of the first.
  """
  processes = [
      p
      for p in module_utils.retrieve_subclass_modules(
          module, random_processes.RandomProcessModule
      )
      if id(p) not in sampled
  ]
  if not processes:
    return
  split_fn = lambda k: tuple(jax.random.split(k, len(processes)))
  for process, key in zip(processes, cx.cmap(split_fn)(rng)):
    process.unconditional_sample(key)
    sampled.add(id(process))


def _format_path(path) -> str:
  """Returns the module attribute path of a state leaf, e.g. `'a/b'`."""
  # Leaves of variables end in an attribute key (`.value`), which is dropped.
  return '/'.join(
      str(getattr(k, 'key', getattr(k, 'idx', k)))
      for k in path
      if not isinstance(k, jax.tree_util.GetAttrKey)
  )
