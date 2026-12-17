"""A `Model` presented as a stateful terrax model, for terrax's trainer.

terrax trains and evaluates models of the stateful `terrax.core.api.Model`
interface, which keep their state in nnx variables. `TerraxModel` holds the
state of a `Model` in such variables: its `ModelState` as a prognostic, the key
of its random processes as randomness and its forcings as a dynamic input.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus import model as model_lib
import numpy as np
from terrax.core import api
from terrax.core import data_specs
from terrax.core import typing

# The spec type of terrax's `api.Model`.
Spec = cx.Coordinate | data_specs.CoordLikeSpec
Specs = Mapping[str, Mapping[str, Spec]]
_ApiSpecs = dict[str, dict[str, Spec]]


def _placeholder(name: str, spec: Spec) -> cx.Field:
  """Returns a field of the coordinate of `spec`, NaN or a fixed time."""
  inner, _ = data_specs.unwrap_optional(spec)
  # A spec is either a `CoordSpec` or a bare coordinate.
  coord = inner.coord if isinstance(inner, data_specs.CoordSpec) else inner
  if name == 'time':
    zero = jdt.to_timedelta(np.zeros(coord.shape, np.int64), 's')
    # coordax fields hold jax_datetime values, but its signature omits them.
    return cx.field(jdt.to_datetime('1970-01-01T00') + zero, coord)  # pyrefly: ignore[bad-argument-type]
  return cx.field(jnp.full(coord.shape, jnp.nan, jnp.float32), coord)


def _placeholders(specs: Specs) -> dict[str, dict[str, cx.Field]]:
  """Returns placeholder datasets with every variable of `specs`."""
  return {
      key: {k: _placeholder(k, v) for k, v in spec.items()}
      for key, spec in specs.items()
  }


def _zeros(shape: jax.ShapeDtypeStruct) -> jax.Array:
  if jnp.issubdtype(shape.dtype, jax.dtypes.prng_key):
    keys = jax.random.split(jax.random.key(0), math.prod(shape.shape))
    return keys.reshape(shape.shape)
  return jnp.zeros(shape.shape, shape.dtype)


def _select(
    dynamic_inputs: Mapping[str, Mapping[str, cx.Field]], specs: Specs
) -> dict[str, dict[str, cx.Field]]:
  """Returns the variables of `dynamic_inputs` described by `specs`."""
  selected = {}
  for key, spec in specs.items():
    dataset = dynamic_inputs.get(key, {})
    if missing := [k for k in spec if k not in dataset]:
      raise ValueError(
          f'Forcings {missing} not found in dataset {key!r} of dynamic inputs'
          f' with datasets {list(dynamic_inputs)}.'
      )
    selected[key] = {k: dataset[k] for k in spec}
  return selected


@final
@nnx.dataclass
class TerraxModel(api.Model):
  """A `Model` with the stateful interface of terrax models.

  `initialize_random_processes` stores the key that `assimilate` passes to
  `Model.initial_state`, `update_dynamic_inputs` stores the forcings, and
  `assimilate`, `advance` and `observe` call `initial_state`, `step` and
  `observe` with the stored state and forcings.

  Before `assimilate`, the state holds zeros of the structure of the model's
  states, since terrax vectorizes models before assimilating. Call
  `initialize_random_processes` before `assimilate`: until then the stored
  key is a fixed placeholder.

  Attributes:
    model: The wrapped model.
  """

  model: model_lib.Model = nnx.data()
  _state: typing.Prognostic = nnx.data(init=False)
  _rng: typing.Randomness = nnx.data(init=False)
  _forcings: typing.DynamicInput = nnx.data(init=False)

  def __post_init__(self):
    forcings = _placeholders(self.model.forcings_spec)
    rng = cx.field(jax.random.key(0))
    # Inputs of the first dataset that selects an initializer.
    key = self.model.initializer.selected_by[0]
    inputs = _placeholders({key: self.model.inputs_spec[key]})
    shapes = nnx.eval_shape(
        lambda m: m.initial_state(inputs, forcings, rng), self.model
    )
    self._state = typing.Prognostic(jax.tree.map(_zeros, shapes))
    self._rng = typing.Randomness(rng)
    self._forcings = typing.DynamicInput(forcings)

  @property
  def timestep(self) -> np.timedelta64:
    return self.model.timestep

  @property
  def inputs_spec(self) -> _ApiSpecs:
    return {
        k: {n: s for n, s in v.items()}
        for k, v in self.model.inputs_spec.items()
    }

  @property
  def dynamic_inputs_spec(self) -> _ApiSpecs:
    # terrax's default collects specs of `DynamicInputModule`s, but the
    # model's forcings are read by modules its adapters hide, or as named
    # values, which declare no dynamic input.
    return {
        k: {n: s for n, s in v.items()}
        for k, v in self.model.forcings_spec.items()
    }

  @property
  def state(self) -> model_lib.ModelState:
    """The current state of the wrapped model."""
    return self._state.get_value()

  def update_dynamic_inputs(
      self, dynamic_inputs: dict[str, dict[str, cx.Field]]
  ) -> None:
    self._forcings.set_value(_select(dynamic_inputs, self.model.forcings_spec))

  # The parent's signature is hidden by its `ensure_unchanged_state_structure`
  # decorator, so pyrefly cannot match this override to it.
  def initialize_random_processes(self, rng: cx.Field) -> None:  # pyrefly: ignore[bad-override-mutable-attribute]
    self._rng.set_value(rng)

  def assimilate(self, inputs: typing.Observation) -> None:
    self._state.set_value(
        self.model.initial_state(
            inputs, self._forcings.get_value(), self._rng.get_value()
        )
    )

  def advance(self) -> None:
    self._state.set_value(
        self.model.step(self._state.get_value(), self._forcings.get_value())
    )

  def observe(self, queries: typing.Queries) -> typing.Observation:
    return self.model.observe(
        self._state.get_value(), queries, self._forcings.get_value()
    )
