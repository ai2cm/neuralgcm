"""Adapter giving a stateful nnx module an explicit context."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, TypeVar, final

import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import normalizations
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing


T = TypeVar('T')

# Pure (array-valued) simulation state of a wrapped module. Opaque to
# everything but the adapter that created it.
NnxContext = nnx.State
Forcings = dict[str, dict[str, cx.Field]]

# Variables carried in contexts: terrax's simulation state, which evolves as a
# model runs (prognostics, diagnostic accumulators, random process samples and
# coupling values).
_CONTEXT = typing.SimulationVariable
# Variables held by the wrapped module rather than carried in its context.
_HELD = nnx.Not(_CONTEXT)
# Held variables that no call may change: everything but dynamic inputs, which
# are set from forcings on every call. This includes parameters, orography,
# transform parameters, normalization statistics and random process parameters,
# and any variable type terrax adds later. A call changing one raises when run
# eagerly; under jit, such changes are dropped without an error (see
# `NnxAdapter._context_after_call`). These are the variables terrax saves in a
# checkpoint (`terrax.core.checkpointing.save_checkpoint`), and an inference
# checkpoint holds them.
CONSTANTS = nnx.All(_HELD, nnx.Not(typing.DynamicInput))
# Normalization statistics, constants except while `StreamNorm` modules with
# `update_stats` set collect them.
NORMALIZATION_STATISTICS = (
    normalizations.StreamingCounter,
    normalizations.StreamingValue,
)


@final
class NnxAdapter(nnx.Module):
  """Wraps a stateful nnx module so its mutable state is passed explicitly.

  terrax modules keep auxiliary state (random process samples, diagnostic
  accumulators, dynamic inputs) in nnx variables that they mutate in place. The
  adapter moves simulation state (`terrax.core.typing.SimulationVariable`)
  into an explicit context. Every other variable other than dynamic inputs is a
  constant, such as a parameter, orography or a normalization statistic, set
  when the module is built or calibrated. A call that changes one raises when
  run eagerly, but under jit the change is dropped without an error. Every
  call merges the context into a fresh copy of the module, sets dynamic inputs
  on the copy from forcings, runs the call, and reads the context back from the
  copy, so the wrapped module itself is not mutated. The exception is
  calibration: while a `StreamNorm` of the wrapped module has `update_stats`
  set, as terrax's `CollectNormalizationStats` sets it, `apply` writes the
  normalization statistics of the copy back to the wrapped module.

  Modules wrapped by different adapters must not share state carried in
  contexts: each adapter carries its own copy, so updates through one would not
  be seen by another. Shared constants and dynamic inputs are fine. Use
  `check_no_shared_state` on a group of adapters to enforce this.
  """

  def __init__(self, module: nnx.Module):
    self.module = module

  def _copy(self, context: NnxContext) -> nnx.Module:
    graphdef, held, _ = nnx.split(self.module, _HELD, ...)
    return nnx.merge(graphdef, held, context, copy=True)

  def _context_of(self, module: nnx.Module) -> NnxContext:
    return nnx.as_pure(nnx.state(module, nnx.Not(_HELD)))

  def init_context(self, rng: cx.Field | None) -> NnxContext:
    """Returns the initial context.

    Diagnostic accumulators are reset. Random processes are sampled from `rng`,
    split across them in module traversal order as
    `terrax.core.api.Model.initialize_random_processes` does.

    Args:
      rng: Key for random processes, or None if the module has none.

    Returns:
      The initial context.
    """
    module = self._copy(self._context_of(self.module))
    for diagnostic in module_utils.retrieve_subclass_modules(
        module, diagnostics.DiagnosticModule
    ):
      diagnostic.reset_diagnostic_state()
    processes = module_utils.retrieve_subclass_modules(
        module, random_processes.RandomProcessModule
    )
    if processes:
      if rng is None:
        raise ValueError(
            f'{type(self.module).__name__} has random processes and needs an'
            ' rng to initialize them.'
        )
      split_fn = lambda k: tuple(jax.random.split(k, len(processes)))
      for process, key in zip(processes, cx.cmap(split_fn)(rng)):
        process.unconditional_sample(key)
    return self._context_after_call(module)

  @property
  def has_random_processes(self) -> bool:
    return bool(
        module_utils.retrieve_subclass_modules(
            self.module, random_processes.RandomProcessModule
        )
    )

  def apply(
      self,
      context: NnxContext,
      forcings: Forcings,
      fn: Callable[[Any], T],
  ) -> tuple[T, NnxContext]:
    """Returns `fn(module)` and the updated context.

    Args:
      context: Context of the wrapped module.
      forcings: Dynamic inputs passed to every dynamic input submodule.
      fn: Function of a copy of the wrapped module holding `context`. Typed
        `Any`, since it calls methods of the wrapped module's own class.

    Returns:
      The result of `fn` and the context after the call.
    """
    module = self._copy(context)
    for dynamic_input in module_utils.retrieve_subclass_modules(
        module, dynamic_io.DynamicInputModule
    ):
      dynamic_input.update_dynamic_inputs(forcings)
    output = fn(module)
    if self._collects_statistics():
      # Before `_context_after_call`, which raises if the copy's constants,
      # statistics among them, differ from the wrapped module's: writing them
      # back first is what lets calibration change them.
      nnx.update(self.module, nnx.state(module, NORMALIZATION_STATISTICS))
    return output, self._context_after_call(module)

  def _collects_statistics(self) -> bool:
    """Returns whether a `StreamNorm` of the module collects statistics."""
    return any(
        norm.update_stats
        for norm in module_utils.retrieve_subclass_modules(
            self.module, transforms.StreamNorm
        )
    )

  def _context_after_call(self, module: nnx.Module) -> NnxContext:
    """Returns the context of a copy, raising if it changed a constant.

    Changes to constants are dropped, since constants are read from the
    wrapped module, so they raise, when checkable, rather than being lost
    silently. Only concrete (eager) values are checked: nnx transforms such as
    `nnx.remat` write every variable they are passed back as a new tracer when
    traced, so a traced value that is a new object need not have changed.
    Under jit, every value is a tracer, so changes to constants are dropped
    without an error.

    Args:
      module: Copy of the wrapped module after a call.

    Returns:
      The context of `module`.
    """
    expected = jax.tree_util.tree_leaves_with_path(
        nnx.state(self.module, CONSTANTS)
    )
    actual = jax.tree.leaves(nnx.state(module, CONSTANTS))
    for (path, b), a in zip(expected, actual, strict=True):
      if a is not b and not isinstance(a, jax.core.Tracer):
        raise ValueError(
            f'{type(self.module).__name__} changed {_format_path(path)!r}'
            ' during a call. Only simulation state'
            ' (`terrax.core.typing.SimulationVariable`) and dynamic inputs may'
            ' change; other variables are constants.'
        )
    return self._context_of(module)

  def advance(self, context: NnxContext) -> NnxContext:
    """Returns the context with every random process advanced once."""
    module = self._copy(context)
    for process in module_utils.retrieve_subclass_modules(
        module, random_processes.RandomProcessModule
    ):
      process.advance()
    return self._context_after_call(module)

  def advance_clocks(
      self, context: NnxContext, timedelta: np.timedelta64
  ) -> NnxContext:
    """Returns the context with temporal diagnostic clocks advanced."""
    module = self._copy(context)
    inputs = {'timedelta': jdt.to_timedelta(timedelta)}
    for diagnostic in module_utils.retrieve_subclass_modules(
        module, diagnostics.TemporalDiagnosticModule
    ):
      diagnostic.advance_clock(inputs)
    return self._context_after_call(module)

  def diagnostic_values(self, context: NnxContext) -> dict[str, cx.Field]:
    """Returns values of the diagnostic modules held in `context`."""
    module = self._copy(context)
    values = {}
    for diagnostic in module_utils.retrieve_subclass_modules(
        module, diagnostics.DiagnosticModule
    ):
      values |= diagnostic.diagnostic_values()
    return values

  def diagnostic_value_names(self) -> set[str]:
    """Returns names of the values of the wrapped diagnostic modules."""
    return set(self.diagnostic_values(self.init_context(None)))

  def _context_variable_paths(self) -> dict[int, str]:
    """Returns the paths of context variables, keyed by variable identity."""
    state = nnx.state(self.module, _CONTEXT)
    leaves = jax.tree_util.tree_leaves_with_path(
        state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    return {id(v): _format_path(path) for path, v in leaves}


def check_no_shared_state(adapters: Iterable[NnxAdapter]) -> None:
  """Raises if modules wrapped by different adapters share context state.

  Constants and dynamic inputs may be shared: constants are never updated by
  calls, and every adapter sets dynamic inputs from the same forcings.

  Args:
    adapters: Adapters to check.
  """
  seen: dict[int, str] = {}
  for adapter in adapters:
    name = type(adapter.module).__name__
    paths = adapter._context_variable_paths()  # pylint: disable=protected-access
    for variable_id, path in paths.items():
      if variable_id in seen:
        raise ValueError(
            f'{name} shares mutable state at {path!r} with {seen[variable_id]},'
            ' which each adapter would update separately.'
        )
    seen |= {k: f'{name} at {path!r}' for k, path in paths.items()}


def _format_path(path) -> str:
  """Returns the module attribute path of a state leaf, e.g. `'a/b'`."""
  # Leaves of variables end in an attribute key (`.value`), which is dropped.
  return '/'.join(
      str(getattr(k, 'key', getattr(k, 'idx', k)))
      for k in path
      if not isinstance(k, jax.tree_util.GetAttrKey)
  )
