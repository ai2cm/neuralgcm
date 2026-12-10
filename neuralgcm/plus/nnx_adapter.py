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
from terrax.core import orographies
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing


T = TypeVar('T')

# Pure (array-valued) nnx state of a wrapped module, excluding constants and
# dynamic inputs. Opaque to everything but the adapter that created it.
NnxContext = nnx.State
Forcings = dict[str, dict[str, cx.Field]]

# Variables that no call may change: parameters, and values set once when the
# module is built, such as orography and land-sea masks.
_CONSTANT = nnx.Any(
    nnx.Param, orographies.OrographyVariable, transforms.TransformParams
)
# Variables held by the wrapped module rather than carried in its context:
# constants, and dynamic inputs, which are set from forcings on every call.
_HELD = nnx.Any(_CONSTANT, typing.DynamicInput)


@final
class NnxAdapter(nnx.Module):
  """Wraps a stateful nnx module so its mutable state is passed explicitly.

  terrax modules keep auxiliary state (random process samples, diagnostic
  accumulators, dynamic inputs) in nnx variables that they mutate in place. The
  adapter moves everything except constants and dynamic inputs into an
  explicit context. Constants are parameters, orography variables and
  transform parameters, which are set when the module is built; a call that
  changes one raises. Every call merges the context into a fresh copy of the
  module, sets dynamic inputs on the copy from forcings, runs the call, and
  reads the context back from the copy, so the wrapped module itself is never
  mutated.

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
    return self._context_of(module)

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
      fn: Function of a copy of the wrapped module holding `context`.

    Returns:
      The result of `fn` and the context after the call.
    """
    module = self._copy(context)
    for dynamic_input in module_utils.retrieve_subclass_modules(
        module, dynamic_io.DynamicInputModule
    ):
      dynamic_input.update_dynamic_inputs(forcings)
    output = fn(module)
    self._check_constants_unchanged(module)
    return output, self._context_of(module)

  def _check_constants_unchanged(self, module: nnx.Module) -> None:
    expected = jax.tree.leaves(nnx.state(self.module, _CONSTANT))
    actual = jax.tree.leaves(nnx.state(module, _CONSTANT))
    if any(a is not b for a, b in zip(actual, expected, strict=True)):
      raise ValueError(
          f'{type(self.module).__name__} changed a constant variable, such as a'
          ' parameter, orography or transform parameter, during a call.'
      )

  def advance(self, context: NnxContext) -> NnxContext:
    """Returns the context with every random process advanced once."""
    module = self._copy(context)
    for process in module_utils.retrieve_subclass_modules(
        module, random_processes.RandomProcessModule
    ):
      process.advance()
    return self._context_of(module)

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
    return self._context_of(module)

  def diagnostic_values(self, context: NnxContext) -> dict[str, cx.Field]:
    """Returns values of the diagnostic modules held in `context`."""
    module = self._copy(context)
    values = {}
    for diagnostic in module_utils.retrieve_subclass_modules(
        module, diagnostics.DiagnosticModule
    ):
      values |= diagnostic.diagnostic_values()
    return values

  def _context_variable_paths(self) -> dict[int, str]:
    """Returns the paths of context variables, keyed by variable identity."""
    state = nnx.state(self.module, nnx.Not(_HELD))
    leaves = jax.tree_util.tree_leaves_with_path(
        state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    return {
        id(v): '/'.join(str(getattr(k, 'key', k)) for k in path)
        for path, v in leaves
    }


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
