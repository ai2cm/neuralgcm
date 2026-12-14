"""A light `OceanStepper`, for tests of what steps it rather than of physics.

Its interval is a few array operations, so tests of the model's own logic
(what it hands its stepper and when, how its state batches, how gradients flow
through an advance) compile and run in moments. It keeps the stepper's
contract (`neuralgcm.ocean.testing.check_interval_contract`), and needs no
fesom-jax.
"""

from __future__ import annotations

from collections.abc import Mapping

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import stepper as stepper_lib

# The rates (1/s) at which the top layer relaxes toward the air's temperature
# and its velocity toward the wind averaged over the nodes.
AIR_RATE = 1e-4
WIND_RATE = 2e-5
# The rate (1/s) at which drag slows every layer's velocity.
DRAG = 1e-5
# The part of the tracers' last change that the next step carries on, as an
# Adams-Bashforth step reads its history.
MEMORY = 0.1

# The state's flag, true until the first step after a cold start is taken.
FIRST_STEP = 'first_step'

_TRACERS = ('temperature', 'salinity')
_VELOCITY = ('u_velocity', 'v_velocity')
# the state's record of each tracer before the last step
_PREVIOUS = {name: f'previous_{name}' for name in _TRACERS}
# the input on whose coordinates each record of a tracer's history is
_PREVIOUS_OF = {previous: name for name, previous in _PREVIOUS.items()}


class LightStepper(stepper_lib.OceanStepper):
  """An ocean stepper whose interval is a few array operations.

  Its inputs are the temperature and salinity on the nodes' layers, the
  eastward and northward velocity on the elements' layers, and optionally the
  sea-surface height on the nodes, flat when absent. Its forcing is the air's
  temperature and the wind on the nodes. Each step:

    adds the held tendencies;
    relaxes the top layer's temperature toward the air's (`AIR_RATE`) and its
      velocity toward the wind averaged over the nodes (`WIND_RATE`);
    slows every layer's velocity by drag (`DRAG`);
    carries on part of the tracers' last change (`MEMORY`).

  The first step after a cold start takes neither the drag nor the tracers'
  history; the state's `FIRST_STEP` flag says whether it is next. The
  sea-surface height is held.
  """

  def __init__(
      self,
      nodes: coordinates.MeshNodes,
      *,
      elements: int,
      levels: int,
      dt: float = 600.0,
      dtype: jnp.dtype = jnp.float32,
  ):
    """Builds the stepper.

    Args:
      nodes: the mesh's nodes.
      elements: the number of the mesh's triangles.
      levels: the number of layers.
      dt: the step (s), positive.
      dtype: the dtype of the state.
    """
    if not dt > 0:
      raise ValueError(f'the step must be a positive time (s), not {dt}')
    self.nodes = nnx.static(nodes)
    self.elements = nnx.static(coordinates.elements(elements))
    self.levels = nnx.static(coordinates.levels(levels))
    self._dt = nnx.static(float(dt))
    self.dtype = nnx.static(jnp.dtype(dtype))

  @property
  def dt(self) -> float:
    return self._dt

  @property
  def input_coordinates(self) -> dict[str, cx.Coordinate]:
    node_volume = cx.coords.compose(self.nodes, self.levels)
    element_volume = cx.coords.compose(self.elements, self.levels)
    return {
        'temperature': node_volume,
        'salinity': node_volume,
        'u_velocity': element_volume,
        'v_velocity': element_volume,
        'sea_surface_height': self.nodes,
    }

  @property
  def required_inputs(self) -> frozenset[str]:
    return frozenset(_TRACERS + _VELOCITY)

  @property
  def forcing_coordinates(self) -> dict[str, cx.Coordinate]:
    return {
        name: self.nodes for name in ('air_temperature', 'u_wind', 'v_wind')
    }

  @property
  def tendency_coordinates(self) -> dict[str, cx.Coordinate]:
    inputs = self.input_coordinates
    return {name: inputs[name] for name in _TRACERS + _VELOCITY}

  def cold_start(self, inputs: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
    coordinates_of = self.input_coordinates
    height = inputs.get('sea_surface_height')
    if height is None:
      height = cx.field(jnp.zeros(self.nodes.shape), self.nodes)
    state = {name: inputs[name] for name in _TRACERS + _VELOCITY}
    state['sea_surface_height'] = height
    # no step before: the tracers' history is the start itself
    state |= {_PREVIOUS[name]: inputs[name] for name in _TRACERS}
    state = {
        name: cx.field(
            jnp.asarray(field.data, self.dtype),
            coordinates_of[_PREVIOUS_OF.get(name, name)],
        )
        for name, field in state.items()
    }
    return state | {FIRST_STEP: cx.field(jnp.asarray(True))}

  def interval(
      self,
      state: Mapping[str, cx.Field],
      forcing: Mapping[str, cx.Field],
      *,
      steps: int,
      tendencies: Mapping[str, cx.Field] | None = None,
  ) -> dict[str, cx.Field]:
    stepper_lib.check_interval_arguments(self, forcing, tendencies)
    held = {
        name: (tendencies or {}).get(name) for name in self.tendency_coordinates
    }
    rates = {
        name: (
            jnp.zeros(state[name].shape, self.dtype)
            if field is None
            else jnp.asarray(field.data, self.dtype)
        )
        for name, field in held.items()
    }
    air = forcing['air_temperature'].data
    wind = {
        'u_velocity': jnp.mean(jnp.asarray(forcing['u_wind'].data)),
        'v_velocity': jnp.mean(jnp.asarray(forcing['v_wind'].data)),
    }
    values = {name: field.data for name, field in state.items()}

    def one_step(carry, _):
      fresh = carry[FIRST_STEP]
      moved = dict(carry)
      moved[FIRST_STEP] = jnp.zeros_like(fresh)
      warming = (
          rates['temperature']
          .at[:, 0]
          .add(AIR_RATE * (air - carry['temperature'][:, 0]))
      )
      changes = {'temperature': warming, 'salinity': rates['salinity']}
      memory = jnp.where(fresh, 0.0, MEMORY)
      for name in _TRACERS:
        previous = _PREVIOUS[name]
        moved[name] = (
            carry[name]
            + self.dt * changes[name]
            + memory * (carry[name] - carry[previous])
        )
        moved[previous] = carry[name]
      drag = jnp.where(fresh, 0.0, DRAG)
      for name in _VELOCITY:
        acceleration = (
            rates[name]
            .at[:, 0]
            .add(WIND_RATE * (wind[name] - carry[name][:, 0]))
        )
        moved[name] = carry[name] + self.dt * (
            acceleration - drag * carry[name]
        )
      return {
          name: moved_values.astype(carry[name].dtype)
          for name, moved_values in moved.items()
      }, None

    values, _ = jax.lax.scan(one_step, values, length=steps)
    return {
        name: cx.field(values[name], cx.get_coordinate(field))
        for name, field in state.items()
    }

  def prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    observed = {
        name: state[name]
        for name in _TRACERS + _VELOCITY + ('sea_surface_height',)
    }
    for name in _TRACERS:
      observed[f'sea_surface_{name}'] = cx.field(
          state[name].data[:, 0], self.nodes
      )
    return observed
