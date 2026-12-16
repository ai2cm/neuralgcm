"""Helpers for the ocean's tests: a light stepper, a small mesh, inputs, and
the stepper contract.

`LightStepper` is an `OceanStepper` for tests of what steps it rather than of
physics. Its interval is a few array operations, so tests of the model's own
logic (what it hands its stepper and when, how its state batches, how
gradients flow through an advance) compile and run in moments, with no
fesom-jax. `check_interval_contract` is what every `OceanStepper` keeps, so
that tests of the model's own logic hold on the light stepper and a real one
alike.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import unittest

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import model as model_lib
from neuralgcm.ocean import stepper as stepper_lib
import numpy as np
from terrax.core import coordinates as terrax_coordinates

# The keys of the ocean's inputs and of its forcing in the dynamic inputs.
OCEAN_KEY = 'ocean'
AIR_KEY = 'air'
# The air's temperature (K) at each hour from the start, which the forcing
# holds over that hour.
AIR_TEMPERATURES = (288.0, 278.0, 298.0)
# The rest of the near-surface air, held over the hours: moist air and
# radiation near balance with a sea of about 15 degC, in SI units.
MOIST_AIR = {
    'specific_humidity': 0.008,  # kg/kg
    'downward_shortwave': 150.0,  # W/m^2
    'downward_longwave': 330.0,  # W/m^2
    'precipitation': 2e-5,  # kg/m^2/s
}
START = '2000-01-01T00'


# The light stepper's rates (1/s) at which the top layer relaxes toward the
# air's temperature and its velocity toward the wind averaged over the nodes.
AIR_RATE = 1e-4
WIND_RATE = 2e-5
# The rate (1/s) at which drag slows every layer's velocity.
DRAG = 1e-5
# The part of the tracers' last change that the next step carries on, as an
# Adams-Bashforth step reads its history.
MEMORY = 0.1

# The light stepper's flag, true until the first step after a cold start.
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
      dt: np.timedelta64 = np.timedelta64(600, 's'),
      dtype: jnp.dtype = jnp.float32,
      node_areas: Sequence[float] | np.ndarray | None = None,
      element_areas: Sequence[float] | np.ndarray | None = None,
      node_wet_levels: Sequence[int] | np.ndarray | None = None,
      element_wet_levels: Sequence[int] | np.ndarray | None = None,
  ):
    """Builds the stepper.

    Args:
      nodes: the mesh's nodes.
      elements: the number of the mesh's triangles.
      levels: the number of layers.
      dt: the step, positive.
      dtype: the dtype of the state.
      node_areas: each node column's area (m^2), the same on every level;
        None for one square metre each.
      element_areas: each element column's, likewise.
      node_wet_levels: the number of levels, from the top, each node column
        holds ocean on; None for every level. The stepper steps dry cells as
        wet ones.
      element_wet_levels: each element column's, likewise.
    """
    if not dt > np.timedelta64(0, 's'):
      raise ValueError(f'the step must be a positive time, not {dt}')
    self.nodes = nnx.static(nodes)
    self.elements = nnx.static(coordinates.elements(elements))
    self.levels = nnx.static(coordinates.levels(levels))
    self._dt = nnx.static(dt)
    self.dtype = nnx.static(jnp.dtype(dtype))
    self._columns = nnx.static(
        tuple(
            None if values is None else tuple(values)
            for values in (
                node_areas,
                element_areas,
                node_wet_levels,
                element_wet_levels,
            )
        )
    )

  @property
  def dt(self) -> np.timedelta64:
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

  def _column(self, layout: str, index: int, default) -> np.ndarray:
    """One of `_columns`' values, or `default` for each column."""
    values = self._columns[index]
    size = self.input_coordinates[layout].shape[0]
    return np.full(size, default) if values is None else np.asarray(values)

  @property
  def cell_areas(self) -> dict[str, cx.Field]:
    """Each column's area on every level."""
    return {
        dim: cx.field(
            np.broadcast_to(
                self._column(layout, index, 1.0)[:, None],
                self.input_coordinates[layout].shape,
            ),
            self.input_coordinates[layout],
        )
        for dim, layout, index in (
            (coordinates.NODES, 'temperature', 0),
            (coordinates.ELEMENTS, 'u_velocity', 1),
        )
    }

  @property
  def ocean_mask(self) -> dict[str, cx.Field]:
    """Each column's cells down to its wet levels."""
    levels = self.levels.shape[0]
    return {
        dim: cx.field(
            np.arange(levels)[None, :]
            < self._column(layout, index, levels)[:, None],
            self.input_coordinates[layout],
        )
        for dim, layout, index in (
            (coordinates.NODES, 'temperature', 2),
            (coordinates.ELEMENTS, 'u_velocity', 3),
        )
    }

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
    seconds = float(self.dt / np.timedelta64(1, 's'))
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
            + seconds * changes[name]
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
        moved[name] = carry[name] + seconds * (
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
    values = {
        name: state[name]
        for name in _TRACERS + _VELOCITY + ('sea_surface_height',)
    }
    for name in _TRACERS:
      values[f'sea_surface_{name}'] = cx.field(
          state[name].data[:, 0], self.nodes
      )
    return values


def some_nodes(size: int = 6) -> coordinates.MeshNodes:
  """Nodes spread over the globe, at distinct positions."""
  return coordinates.MeshNodes(
      np.linspace(0.0, 288.0, size), np.linspace(-80.0, 80.0, size)
  )


def light_stepper() -> LightStepper:
  """A light stepper on a small mesh of six nodes, eight triangles, 3 layers."""
  return LightStepper(some_nodes(), elements=8, levels=3)


# The dry cells of `dry_cell_stepper`'s mesh: each node column's area (m^2)
# and the levels it holds water on, from the top, of three, the third holding
# water at two nodes only; and each element column's, of the eight triangles.
NODE_AREAS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
NODE_WET_LEVELS = np.array([3, 3, 2, 1, 2, 1])
ELEMENT_AREAS = np.array([2.0, 1.0, 4.0, 3.0, 1.0, 2.0, 5.0, 1.0])
ELEMENT_WET_LEVELS = np.array([2, 3, 1, 2, 2, 1, 3, 1])


def column_areas(
    areas: np.ndarray, wet_levels: np.ndarray, levels: int = 3
) -> np.ndarray:
  """Each column's area on the levels it holds water on, zero below."""
  wet = np.arange(levels)[None, :] < np.asarray(wet_levels)[:, None]
  return np.where(wet, np.asarray(areas)[:, None], 0.0)


def dry_cell_stepper(
    node_areas: np.ndarray = NODE_AREAS,
    node_wet_levels: np.ndarray = NODE_WET_LEVELS,
) -> LightStepper:
  """`light_stepper`'s mesh with columns of different areas and depths.

  Its elements are as `ELEMENT_AREAS` and `ELEMENT_WET_LEVELS` give them.
  """
  plain = light_stepper()
  return LightStepper(
      plain.nodes,
      elements=plain.elements.shape[0],
      levels=plain.levels.shape[0],
      node_areas=node_areas,
      element_areas=ELEMENT_AREAS,
      node_wet_levels=node_wet_levels,
      element_wet_levels=ELEMENT_WET_LEVELS,
  )


def forecast_with_errors(
    stepper: stepper_lib.OceanStepper,
) -> tuple[dict[str, cx.Field], dict[str, cx.Field], dict[str, np.ndarray]]:
  """A target of the stepper's inputs, a forecast of them and its errors.

  The error differs in every cell, and on dry cells it is huge, so that
  weighing them at all shows.

  Returns:
    The forecast, the target and the forecast less the target, by name.
  """
  rng = np.random.default_rng(0)
  wet = {dim: np.asarray(mask.data) for dim, mask in stepper.ocean_mask.items()}
  forecast, target, errors = {}, {}, {}
  for name, coordinate in stepper.input_coordinates.items():
    values = rng.normal(size=coordinate.shape)
    error = rng.uniform(0.5, 2.0, size=coordinate.shape)
    if coordinates.LEVELS in coordinate.dims:
      on_nodes = coordinates.NODES in coordinate.dims
      columns = coordinates.NODES if on_nodes else coordinates.ELEMENTS
      error = np.where(wet[columns], error, 1e6)
    errors[name] = error
    target[name] = cx.field(values.astype(np.float32), coordinate)
    forecast[name] = cx.field((values + error).astype(np.float32), coordinate)
  return forecast, target, errors


def _time_field(times: jdt.Datetime, *axes: cx.Coordinate) -> cx.Field:
  """`times` as a field on `axes`."""
  # coordax's annotation of cx.field leaves out the jax_datetime values it
  # takes, as neuralgcm.classical.primitive_equations notes too
  return cx.field(times, *axes)  # pyrefly: ignore[bad-argument-type]


def start_time(hours: int = 0) -> cx.Field:
  """The time `hours` after `START`, as the ocean's inputs carry it."""
  return _time_field(
      jdt.to_datetime(START) + jdt.to_timedelta(np.timedelta64(hours, 'h'))
  )


def ocean_inputs(
    stepper: stepper_lib.OceanStepper, *, hours: int = 0, warmer: float = 0.0
) -> dict[str, dict[str, cx.Field]]:
  """A stable ocean in motion, `warmer` K warmer, starting `hours` in.

  Each of the stepper's inputs, none of them zero: warmer toward the equator
  and the surface, fresher toward the poles, with a current to the south-east
  at the surface and a sea surface higher in the north.

  Args:
    stepper: the stepper whose inputs these are, some of the temperature,
      salinity, u_velocity, v_velocity and sea_surface_height.
    hours: the hours after `START` the ocean starts at.
    warmer: kelvin added to the temperature.

  Returns:
    The inputs under `OCEAN_KEY`.

  Raises:
    ValueError: the stepper takes an input this ocean has no values of.
  """
  fields = {'time': start_time(hours)}
  for name, coordinate in stepper.input_coordinates.items():
    shape = coordinate.shape
    depth = np.linspace(1.0, 0.5, shape[-1]) if len(shape) > 1 else 1.0
    if coordinates.NODE_LATITUDE in coordinate.fields:
      degrees = np.asarray(coordinate.fields[coordinates.NODE_LATITUDE].data)
      latitude = np.deg2rad(degrees)
      across = latitude.reshape(latitude.shape + (1,) * (len(shape) - 1))
    else:
      across = np.zeros(shape)
    if name == 'temperature':
      values = 275.0 + warmer + 20.0 * np.cos(across) * depth
    elif name == 'salinity':
      values = 34.0 + np.cos(across) * depth
    elif name == 'u_velocity':
      values = 0.1 * np.ones(shape) * depth
    elif name == 'v_velocity':
      values = -0.05 * np.ones(shape) * depth
    elif name == 'sea_surface_height':
      values = 0.5 + 0.3 * np.sin(across)
    else:
      raise ValueError(f'ocean_inputs has no values of {name}')
    values = np.broadcast_to(values, shape)
    fields[name] = cx.field(jnp.asarray(values, jnp.float32), coordinate)
  return {OCEAN_KEY: fields}


def air_inputs(
    stepper: stepper_lib.OceanStepper,
    temperatures: Sequence[float] = AIR_TEMPERATURES,
) -> dict[str, dict[str, cx.Field]]:
  """Hourly air from `START`, as dynamic inputs.

  The air's temperature is each of `temperatures` (K) in turn, and its wind
  blows south-east, strengthening by 1 m/s each hour; any of `MOIST_AIR` the
  stepper takes holds its value.

  Args:
    stepper: the stepper the air forces, whose forcing is the air's
      temperature, its wind and some of `MOIST_AIR` on its nodes.
    temperatures: the air's temperature at each hour.

  Returns:
    The forcing under `AIR_KEY`, with its times.

  Raises:
    ValueError: the stepper takes a forcing this air has no values of.
  """
  hours = np.arange(len(temperatures)) * np.timedelta64(1, 'h')
  timedelta = terrax_coordinates.TimeDelta(hours)
  times = jdt.to_datetime(START) + jdt.to_timedelta(hours)
  fields = {'time': _time_field(times, timedelta)}
  for name, coordinate in stepper.forcing_coordinates.items():
    if name == 'air_temperature':
      per_hour = np.asarray(temperatures)
    elif name in ('u_wind', 'v_wind'):
      # a wind that strengthens by 1 m/s each hour, so each hour's differs
      start = 5.0 if name == 'u_wind' else -2.0
      per_hour = start + np.arange(len(temperatures))
    elif name in MOIST_AIR:
      per_hour = np.full(len(temperatures), MOIST_AIR[name])
    else:
      raise ValueError(f'air_inputs has no values of {name}')
    values = np.broadcast_to(
        per_hour.reshape((-1,) + (1,) * coordinate.ndim),
        timedelta.shape + coordinate.shape,
    )
    fields[name] = cx.field(
        jnp.asarray(values, jnp.float32), timedelta, coordinate
    )
  return {AIR_KEY: fields}


def ocean_model(
    stepper: stepper_lib.OceanStepper,
    model_timestep: np.timedelta64 = np.timedelta64(1, 'h'),
) -> model_lib.OceanModel:
  """An ocean on `stepper`, forced by the dynamic inputs under `AIR_KEY`."""
  return model_lib.OceanModel(
      stepper=stepper,
      forcing=model_lib.forcing_from_dynamic_inputs(stepper, AIR_KEY),
      model_timestep=model_timestep,
      data_key=OCEAN_KEY,
  )


def forcing_of_hour(
    stepper: stepper_lib.OceanStepper,
    hour: int,
    temperatures: Sequence[float] = AIR_TEMPERATURES,
) -> dict[str, cx.Field]:
  """One record of the air of `air_inputs`: that of `hour`."""
  air = air_inputs(stepper, temperatures)[AIR_KEY]
  return {
      name: cx.field(air[name].data[hour], coordinate)
      for name, coordinate in stepper.forcing_coordinates.items()
  }


def check_interval_contract(
    test: unittest.TestCase,
    stepper: stepper_lib.OceanStepper,
    inputs: Mapping[str, cx.Field],
    forcing: Mapping[str, cx.Field],
    other_forcing: Mapping[str, cx.Field],
    tendencies: Mapping[str, cx.Field],
    steps: int = 3,
) -> None:
  """Checks that `stepper` keeps `OceanStepper.interval`'s contract.

  A cold start gives a state of the same fields, coordinates and dtypes
  whether it is given the inputs it can do without or not, and whatever the
  inputs' dtype; its prognostic values include each input, on the input's
  coordinate.

  From a cold start on `inputs`, or from the state an interval later, under
  `forcing` or `other_forcing`, with `tendencies` held (in their dtype or
  another) or zero:

    every interval gives a finite state of the start's fields, coordinates and
      dtypes, as one jitted program, with the state and tendencies traced;
    each held tendency moves what it is a tendency of;
    each field of the forcing acts: swapped for the other forcing's, it
      gives another state;
    the state carries its history: two intervals give the state one interval
      of their steps gives, to rounding;
    the prognostic values are differentiable with respect to the tendencies,
      with finite gradients not all zero.

  What an interval is handed, the model checks (`OceanModel`), so this does
  not ask the stepper to refuse anything.

  Args:
    test: the test case to assert with.
    stepper: the stepper to check.
    inputs: the inputs the state starts from, all the stepper takes; others
      are left out.
    forcing: one record of the stepper's forcing.
    other_forcing: another record, differing from `forcing` in every field
      enough to change the state.
    tendencies: a tendency of each of `stepper.tendency_coordinates`.
    steps: the steps of each interval.
  """
  inputs = {
      name: inputs[name] for name in stepper.input_coordinates if name in inputs
  }
  start = stepper.cold_start(inputs)
  optional = set(stepper.input_coordinates) - stepper.required_inputs
  starts = {
      'without_optional_inputs': {
          name: field for name, field in inputs.items() if name not in optional
      },
      'from_another_dtype': _in_another_dtype(inputs),
  }
  for start_name, given in starts.items():
    with test.subTest(start_name):
      _assert_like(test, stepper.cold_start(given), start)
  values = stepper.prognostic_values(start)
  for name, coordinate in stepper.input_coordinates.items():
    with test.subTest(f'has_the_value_of_{name}'):
      test.assertIn(name, values)
      test.assertEqual(cx.get_coordinate(values[name]), coordinate)
  no_tendencies = jax.tree.map(jnp.zeros_like, dict(tendencies))

  @jax.jit
  def run(state, forcing, tendencies):
    return stepper.interval(state, forcing, steps=steps, tendencies=tendencies)

  stepped = run(start, forcing, no_tendencies)
  runs = {
      'stepped': stepped,
      'held': run(start, forcing, tendencies),
      'held_in_another_dtype': run(
          start, forcing, _in_another_dtype(tendencies)
      ),
      'continued': run(stepped, forcing, no_tendencies),
      'under_other_forcing': run(start, other_forcing, no_tendencies),
  }
  for run_name, state in runs.items():
    with test.subTest(run_name):
      _assert_like(test, state, start)
      for name, field in state.items():
        test.assertTrue(np.all(np.isfinite(field.data)), msg=name)

  def differ(one, other, names=None):
    one = stepper.prognostic_values(one)
    other = stepper.prognostic_values(other)
    return any(
        not np.array_equal(
            np.asarray(one[name].data), np.asarray(other[name].data)
        )
        for name in (names or one)
    )

  for name in tendencies:
    test.assertTrue(differ(runs['held'], stepped, [name]), msg=name)
  for name in forcing:
    with test.subTest(f'the_forcing_of_{name}_acts'):
      swapped = dict(forcing) | {name: other_forcing[name]}
      test.assertTrue(differ(run(start, swapped, no_tendencies), stepped))
  unbroken = jax.jit(
      lambda state, forcing: stepper.interval(state, forcing, steps=2 * steps)
  )(start, forcing)
  for name, field in runs['continued'].items():
    with test.subTest(f'carries_the_history_of_{name}'):
      assert_close(field.data, unbroken[name].data, steps=2 * steps)

  def mean_value(tendencies):
    state = stepper.interval(start, forcing, steps=steps, tendencies=tendencies)
    return sum(
        jnp.mean(jnp.asarray(field.data))
        for field in stepper.prognostic_values(state).values()
    )

  gradients = jax.jit(jax.grad(mean_value))(dict(tendencies))
  leaves = jax.tree.leaves(gradients)
  test.assertTrue(all(np.all(np.isfinite(leaf)) for leaf in leaves))
  test.assertTrue(any(np.any(leaf != 0.0) for leaf in leaves))


def _in_another_dtype(fields: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
  """`fields` in bfloat16, a dtype no stepper keeps its state in."""
  return {
      name: cx.field(
          jnp.asarray(field.data, jnp.bfloat16), cx.get_coordinate(field)
      )
      for name, field in fields.items()
  }


def assert_close(
    actual: jax.typing.ArrayLike,
    expected: jax.typing.ArrayLike,
    steps: int,
    err_msg: str = '',
) -> None:
  """Asserts `actual` is `expected` to the rounding of `steps` steps.

  Programs compiled apart may round each step's few operations differently, by
  an ulp or so of the array's dtype; this allows four per step, of the array's
  largest value. Other dtypes, such as a flag's, must be equal.

  Args:
    actual: the array to check.
    expected: the array it should be.
    steps: the steps that made each.
    err_msg: the message to fail with.
  """
  actual, expected = np.asarray(actual), np.asarray(expected)
  if np.issubdtype(actual.dtype, np.floating):
    rounding = 4 * steps * float(np.finfo(actual.dtype).eps)
    largest = float(np.max(np.abs(expected), initial=0.0))
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=rounding * largest, err_msg=err_msg
    )
  else:
    np.testing.assert_array_equal(actual, expected, err_msg=err_msg)


def _assert_like(
    test: unittest.TestCase,
    state: Mapping[str, cx.Field],
    start: Mapping[str, cx.Field],
) -> None:
  """Asserts `state` has `start`'s fields, on its coordinates and dtypes."""
  test.assertEqual(set(state), set(start))
  for name, field in state.items():
    test.assertEqual(
        cx.get_coordinate(field), cx.get_coordinate(start[name]), msg=name
    )
    test.assertEqual(field.dtype, start[name].dtype, msg=name)
