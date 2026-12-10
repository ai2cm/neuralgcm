"""Values shared between the components of a model.

Components wrapped by different `NnxAdapter`s cannot share mutable state, so
values one component computes and others read are owned by the model and passed
to every component alongside forcings, see `with_shared_values`. Shared values
are samples of the model's shared random processes and values of its tendency
diagnostics. Components read them through a `SharedValues` submodule.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import final

import coordax as cx
from flax import nnx
import jax.numpy as jnp
from neuralgcm.plus import nnx_adapter
from terrax.core import dynamic_io
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing

# Forcings key under which a model passes shared values to its components.
_SHARED_VALUES_KEY = 'model:shared'


def with_shared_values(
    forcings: nnx_adapter.Forcings, values: dict[str, cx.Field]
) -> nnx_adapter.Forcings:
  """Returns `forcings` with `values` added as shared values.

  Args:
    forcings: Forcings passed to the components of a model.
    values: Shared values, read by `SharedValues` submodules of components.

  Returns:
    Forcings to pass to the components.
  """
  if _SHARED_VALUES_KEY in forcings:
    raise ValueError(
        f'Forcings key {_SHARED_VALUES_KEY!r} is reserved for shared values.'
    )
  return forcings | {_SHARED_VALUES_KEY: values}


def merge_shared_values(
    shared: dict[str, cx.Field], values: dict[str, cx.Field], source: str
) -> dict[str, cx.Field]:
  """Returns `shared` with `values` of `source` added, raising on overlap."""
  if duplicate := set(shared) & set(values):
    raise ValueError(
        f'Shared values {sorted(duplicate)} of {source!r} are already shared'
        ' by another random process or diagnostic.'
    )
  return shared | values


@final
class SharedValues(dynamic_io.DynamicInputModule):
  """Exposes the shared values a model passes with forcings.

  Values are set from forcings like other dynamic inputs, see
  `with_shared_values`, and are those of the current call rather than a time
  series. Several modules may hold the same `SharedValues` instance.
  """

  def __init__(self):
    self.values = typing.DynamicInput({})

  def update_dynamic_inputs(self, dynamic_inputs) -> None:
    if _SHARED_VALUES_KEY not in dynamic_inputs:
      raise ValueError(
          f'Shared values {_SHARED_VALUES_KEY!r} not found in dynamic inputs'
          f' with keys {sorted(dynamic_inputs)}, they are only set when called'
          ' by a model.'
      )
    self.values.set_value(dict(dynamic_inputs[_SHARED_VALUES_KEY]))

  def __call__(self, time: cx.Field | None = None) -> dict[str, cx.Field]:
    """Returns all shared values, which do not depend on `time`."""
    del time  # unused
    return self.values.get_value()

  def get(self, keys: Sequence[str]) -> dict[str, cx.Field]:
    """Returns the shared values of `keys`."""
    values = self.values.get_value()
    if missing := [k for k in keys if k not in values]:
      raise ValueError(
          f'Shared values {missing} not found, available: {sorted(values)}.'
      )
    return {k: values[k] for k in keys}

  @property
  def inputs_spec(self) -> dict[str, dict[str, cx.Coordinate]]:
    """Returns no specification: shared values are computed by the model."""
    return {}


@final
class SharedValueFeatures(transforms.TransformABC):
  """Returns shared values as features, ignoring inputs.

  Replaces `RandomnessFeatures` of a random process and
  `DiagnosticValueFeatures` of a diagnostic shared by several components.
  """

  def __init__(self, shared: SharedValues, keys: Sequence[str]):
    self.shared = shared
    self.keys = tuple(keys)

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    del inputs  # unused
    return self.shared.get(self.keys)


@final
class ConstrainWaterBudget(transforms.TransformABC):
  """Constrains precipitation or evaporation by shared precipitation + evap.

  Equivalent to `terrax.atmosphere.transforms.ConstrainWaterBudget`, reading
  precipitation plus evaporation from shared values rather than from a
  diagnostic module. The constrained variable is limited to its sign
  (precipitation positive, evaporation negative) and to the budget, and the
  other variable is diagnosed as the remainder of the budget.
  """

  def __init__(
      self,
      shared: SharedValues,
      *,
      var_to_constrain: str,
      precipitation_key: str,
      evaporation_key: str,
      p_plus_e_key: str = 'precipitation_plus_evaporation_rate',
  ):
    if var_to_constrain not in (precipitation_key, evaporation_key):
      raise ValueError(
          f'{var_to_constrain=} should be either {precipitation_key=} or'
          f' {evaporation_key=}.'
      )
    self.shared = shared
    self.var_to_constrain = var_to_constrain
    self.precipitation_key = precipitation_key
    self.evaporation_key = evaporation_key
    self.p_plus_e_key = p_plus_e_key

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    [p_plus_e] = self.shared.get([self.p_plus_e_key]).values()
    if self.var_to_constrain not in inputs:
      raise ValueError(f'{self.var_to_constrain} not in {inputs.keys()=}')
    observation = inputs[self.var_to_constrain]
    if self.var_to_constrain == self.precipitation_key:
      diagnosed_key = self.evaporation_key
      bound = lambda x, a, b: jnp.maximum(x, jnp.maximum(a, b))
    else:
      diagnosed_key = self.precipitation_key
      bound = lambda x, a, b: jnp.minimum(x, jnp.minimum(a, b))
    constrained = cx.cmap(bound)(observation, p_plus_e, 0)
    return {
        self.var_to_constrain: constrained,
        diagnosed_key: p_plus_e - constrained,
    }


@final
class SharedRandomProcess(nnx.Module):
  """A random process shared by several components of a model.

  Its sample on `coord` is a shared value, advanced once per physics step.
  Replaces a `RandomnessFeatures` instance held by several components.
  """

  def __init__(
      self,
      process: random_processes.RandomProcessModule,
      coord: cx.Coordinate,
  ):
    self.process = nnx_adapter.NnxAdapter(process)
    self.coord = coord

  def init_context(self, rng: cx.Field) -> nnx_adapter.NnxContext:
    """Returns the initial context, sampling the process from `rng`."""
    return self.process.init_context(rng)

  def value(self, context: nnx_adapter.NnxContext) -> cx.Field:
    """Returns the current sample on `coord`."""
    value, _ = self.process.apply(
        context, {}, lambda m: m.state_values(self.coord)
    )
    return value

  def advance(
      self, context: nnx_adapter.NnxContext
  ) -> nnx_adapter.NnxContext:
    """Returns the context advanced by one step of the process."""
    return self.process.advance(context)
