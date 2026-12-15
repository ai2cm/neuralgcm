"""Values shared between the components of a model.

Components wrapped by different `NnxAdapter`s cannot share mutable state, so
values one component computes and others read are owned by the model and passed
to every component alongside forcings, see `with_shared_values`. Shared values
are samples of the model's shared random processes and values of its tendency
diagnostics. Components read them through a `SharedValues` submodule.

Which values a component can read depends on when it is called. Learned physics
reads only random samples, since it runs before the tendency diagnostics of
its step. The k-th tendency diagnostic additionally reads values of the
diagnostics before it, updated earlier in the same step. Operators and the
initializer read every shared value. A model checks when built that each
component reads only values available to it, see `check_shared_keys`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
import contextlib
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import nnx_adapter
from terrax.core import data_specs
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import random_processes
from terrax.core import transforms
from terrax.core import typing

# Forcings key under which a model passes shared values to its components.
_SHARED_VALUES_KEY = 'model:shared'
# Name of the shared precipitation plus evaporation, a tendency diagnostic
# that `ConstrainWaterBudget` reads.
P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'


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
  _check_disjoint(shared, values, source)
  return shared | values


def add_shared_names(
    names: Collection[str], new: Collection[str], source: str
) -> set[str]:
  """Returns `names` with `new` of `source` added, raising on overlap."""
  _check_disjoint(names, new, source)
  return set(names) | set(new)


def _check_disjoint(
    names: Collection[str], new: Collection[str], source: str
) -> None:
  if duplicate := set(names) & set(new):
    raise ValueError(
        f'Shared values {sorted(duplicate)} of {source!r} are already shared'
        ' by another random process or diagnostic.'
    )


def check_shared_keys(
    module: nnx.Module, available: Collection[str], component: str
) -> None:
  """Raises if `module` reads shared values not in `available`.

  Args:
    module: Module whose `SharedValueFeatures` and `ConstrainWaterBudget`
      submodules read shared values. These are the only readers, since
      `SharedValues` can only be read by key.
    available: Names of the shared values available to `module` when called.
    component: Description of `module` used in errors.
  """
  readers = [
      *module_utils.retrieve_subclass_modules(module, SharedValueFeatures),
      *module_utils.retrieve_subclass_modules(module, ConstrainWaterBudget),
  ]
  for reader in readers:
    if missing := [k for k in reader.shared_keys if k not in available]:
      raise ValueError(
          f'{component} reads shared values {missing} that are not available'
          f' to it, available: {sorted(available)}. Learned physics reads'
          ' only random samples, and a tendency diagnostic reads values of'
          ' the diagnostics before it.'
      )


@final
class SharedValues(dynamic_io.DynamicInputModule):
  """Exposes the shared values a model passes with forcings.

  Values are set from forcings like other dynamic inputs, see
  `with_shared_values`, and are those of the current call rather than a time
  series. Several modules may hold the same `SharedValues` instance.
  """

  def __init__(self):
    self.values = typing.DynamicInput({})

  def update_dynamic_inputs(self, dynamic_inputs: nnx_adapter.Forcings) -> None:
    if _SHARED_VALUES_KEY not in dynamic_inputs:
      raise ValueError(
          f'Shared values {_SHARED_VALUES_KEY!r} not found in dynamic inputs'
          f' with keys {sorted(dynamic_inputs)}, they are only set when called'
          ' by a model.'
      )
    self.values.set_value(dict(dynamic_inputs[_SHARED_VALUES_KEY]))

  def __call__(self, time: cx.Field | None = None) -> dict[str, cx.Field]:
    """Raises, since shared values must be read by key with `get`.

    Reading by key lets a model check at build that every value a component
    reads is available to it, see `check_shared_keys`.
    """
    raise TypeError(
        'Read shared values with `SharedValues.get(keys)`, so a model can'
        ' check that they are available.'
    )

  def get(self, keys: Sequence[str]) -> dict[str, cx.Field]:
    """Returns the shared values of `keys`."""
    values = self.values.get_value()
    if missing := [k for k in keys if k not in values]:
      raise ValueError(
          f'Shared values {missing} not found, available: {sorted(values)}.'
      )
    return {k: values[k] for k in keys}

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Returns no specification: shared values are computed by the model."""
    return {}

  @contextlib.contextmanager
  def placeholders(self, shapes: Mapping[str, cx.Field]) -> Iterator[None]:
    """Sets values to `shapes` within the context, as when building.

    Components evaluate the output shapes of their features when built, which
    reads shared values before a model has computed any.

    Args:
      shapes: Shapes of the shared values, such as `jax.ShapeDtypeStruct`
        fields.

    Yields:
      Nothing; values are restored on exit.
    """
    previous = self.values.get_value()
    self.values.set_value(dict(shapes))
    try:
      yield
    finally:
      self.values.set_value(previous)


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

  @property
  def shared_keys(self) -> tuple[str, ...]:
    """Names of the shared values read."""
    return self.keys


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

  @property
  def shared_keys(self) -> tuple[str, ...]:
    """Names of the shared values read."""
    return (P_PLUS_E_KEY,)

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    [p_plus_e] = self.shared.get([P_PLUS_E_KEY]).values()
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
    return inputs | {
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

  def sample_shape(self) -> cx.Field:
    """Returns the shape of samples, as a `jax.ShapeDtypeStruct` field."""
    return jax.eval_shape(
        lambda key: self.value(self.init_context(cx.field(key))),
        jax.random.key(0),
    )

  def value(self, context: nnx_adapter.NnxContext) -> cx.Field:
    """Returns the current sample on `coord`."""
    value, _ = self.process.apply(
        context, {}, lambda m: m.state_values(self.coord)
    )
    return value

  def advance(self, context: nnx_adapter.NnxContext) -> nnx_adapter.NnxContext:
    """Returns the context advanced by one step of the process."""
    return self.process.advance(context)
