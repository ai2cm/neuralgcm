"""A `Model` presented as a terrax model, for terrax's trainer.

terrax trains and evaluates models of the stateful `terrax.core.api.Model`
interface, which keep their state in nnx variables. `as_terrax_model` returns
one for a `Model`: terrax's `StatefulModel` holds the state, and
`TerraxFunctionalModel` maps its `SimulationState` to the `ModelState` of the
`Model`.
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
from neuralgcm.plus import physics_step as physics_step_lib
import numpy as np
from terrax.core import api
from terrax.core import data_specs
from terrax.core import functional_api
from terrax.core import typing

# The spec type of terrax's `api.Model`.
Spec = cx.Coordinate | data_specs.CoordLikeSpec
Specs = Mapping[str, Mapping[str, Spec]]
_ApiSpecs = dict[str, dict[str, Spec]]

# Key of the key of the random processes, in the randomness of a state.
_RNG = 'rng'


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


def _simulation_state(
    state: model_lib.ModelState, rng: cx.Field
) -> functional_api.State:
  """Returns `state` and the key it was initialized with, by kind of state."""
  context = state.context
  return typing.SimulationState(
      prognostics=dict(state.prognostics),
      diagnostics={'tendency': context.physics_step.tendency_diagnostics},
      randomness={
          _RNG: rng,
          'physics_step': context.physics_step.randomness,
          'operators': context.operator_randomness,
          'shared': context.shared_randomness,
      },
  )


def _model_state(state: functional_api.State) -> model_lib.ModelState:
  """Returns the state of a `Model` that `_simulation_state` took apart."""
  randomness = state.randomness
  return model_lib.ModelState(
      prognostics=state.prognostics,
      context=model_lib.ModelContext(
          physics_step=physics_step_lib.PhysicsStepContext(
              randomness=randomness['physics_step'],
              tendency_diagnostics=state.diagnostics['tendency'],
          ),
          operator_randomness=randomness['operators'],
          shared_randomness=randomness['shared'],
      ),
  )


@final
@nnx.dataclass
class TerraxFunctionalModel(functional_api.FunctionalModel):
  """A `Model` with the interface of terrax models that hold no state.

  The randomness of a state includes the key that `initial_state` was called
  with. `assimilate` passes it to `Model.initial_state`, so it replaces the
  whole state: prognostics from the inputs, random processes sampled from the
  key and fresh tendency diagnostics.

  Attributes:
    model: The wrapped model.
  """

  model: model_lib.Model = nnx.data()

  def initial_state(self, rng: cx.Field) -> functional_api.State:
    forcings = _placeholders(self.model.forcings_spec)
    # Inputs of the first dataset that selects an initializer.
    key = self.model.initializer.selected_by[0]
    inputs = _placeholders({key: self.model.inputs_spec[key]})
    shapes = nnx.eval_shape(
        lambda m: m.initial_state(inputs, forcings, rng).prognostics, self.model
    )
    state = model_lib.ModelState(
        jax.tree.map(_zeros, shapes), self.model.initial_context(rng)
    )
    return _simulation_state(state, rng)

  def assimilate(
      self,
      state: functional_api.State,
      inputs: typing.Observation,
      dynamic_inputs: functional_api.DynamicInputs,
  ) -> functional_api.State:
    rng = state.randomness[_RNG]
    return _simulation_state(
        self.model.initial_state(inputs, dynamic_inputs, rng), rng
    )

  def advance(
      self,
      state: functional_api.State,
      dynamic_inputs: functional_api.DynamicInputs,
  ) -> functional_api.State:
    return _simulation_state(
        self.model.step(_model_state(state), dynamic_inputs),
        state.randomness[_RNG],
    )

  def observe(
      self,
      state: functional_api.State,
      queries: typing.Queries,
      dynamic_inputs: functional_api.DynamicInputs,
  ) -> typing.Observation:
    return self.model.observe(_model_state(state), queries, dynamic_inputs)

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
  def dynamic_input_coords(self) -> dict[str, dict[str, cx.Coordinate]]:
    return self.model.forcing_coords


def as_terrax_model(model: model_lib.Model) -> api.Model:
  """Returns `model` as a stateful terrax model.

  Call `initialize_random_processes` before `assimilate`: until then the
  stored key is a fixed placeholder.
  """
  return functional_api.StatefulModel(TerraxFunctionalModel(model))
