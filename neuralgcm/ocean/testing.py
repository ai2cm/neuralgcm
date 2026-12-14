"""Helpers for the ocean's tests: a small mesh, inputs, and the stepper contract.

`check_interval_contract` is what every `OceanStepper` keeps, so that tests of
the model's own logic hold on the light stepper and the real one alike.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import unittest

import coordax as cx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import light_stepper as light_stepper_lib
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
START = '2000-01-01T00'


def some_nodes(size: int = 6) -> coordinates.MeshNodes:
  """Nodes spread over the globe, at distinct positions."""
  return coordinates.MeshNodes(
      np.linspace(0.0, 288.0, size), np.linspace(-80.0, 80.0, size)
  )


def light_stepper() -> light_stepper_lib.LightStepper:
  """A light stepper on a small mesh of six nodes, eight triangles, 3 layers."""
  return light_stepper_lib.LightStepper(some_nodes(), elements=8, levels=3)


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
  """Hourly air from `START`, at each of `temperatures` (K), as dynamic inputs.

  Args:
    stepper: the stepper the air forces, whose forcing is the air's
      temperature and wind on its nodes.
    temperatures: the air's temperature at each hour.

  Returns:
    The forcing under `AIR_KEY`, with its times.
  """
  hours = np.arange(len(temperatures)) * np.timedelta64(1, 'h')
  timedelta = terrax_coordinates.TimeDelta(hours)
  times = jdt.to_datetime(START) + jdt.to_timedelta(hours)
  fields = {'time': _time_field(times, timedelta)}
  for name, coordinate in stepper.forcing_coordinates.items():
    per_hour = (
        np.asarray(temperatures)
        if name == 'air_temperature'
        else np.full(len(temperatures), 5.0 if name == 'u_wind' else -2.0)
    )
    values = np.broadcast_to(
        per_hour.reshape((-1,) + (1,) * coordinate.ndim),
        timedelta.shape + coordinate.shape,
    )
    fields[name] = cx.field(
        jnp.asarray(values, jnp.float32), timedelta, coordinate
    )
  return {AIR_KEY: fields}


def ocean_model(
    stepper: stepper_lib.OceanStepper, timestep_hours: int = 1
) -> model_lib.PhysicsOceanModel:
  """An ocean on `stepper`, forced by the dynamic inputs under `AIR_KEY`."""
  return model_lib.PhysicsOceanModel(
      stepper=stepper,
      forcing=model_lib.forcing_from_dynamic_inputs(stepper, AIR_KEY),
      timestep_hours=timestep_hours,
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
    the forcing acts: the other forcing gives another state;
    the state carries its history: two intervals give the state one interval
      of their steps gives, to rounding;
    the prognostic values are differentiable with respect to the tendencies,
      with finite gradients not all zero;
    an interval refuses a forcing lacking a field, a tendency of something
      it holds no tendency of, and either on another coordinate.

  Args:
    test: the test case to assert with.
    stepper: the stepper to check.
    inputs: the inputs the state starts from, all the stepper takes; others
      are left out.
    forcing: one record of the stepper's forcing.
    other_forcing: another record, different enough to change the state.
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
  observed = stepper.prognostic_values(start)
  for name, coordinate in stepper.input_coordinates.items():
    with test.subTest(f'observes_{name}'):
      test.assertIn(name, observed)
      test.assertEqual(cx.get_coordinate(observed[name]), coordinate)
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
  test.assertTrue(differ(runs['under_other_forcing'], stepped))
  unbroken = jax.jit(
      lambda state, forcing: stepper.interval(state, forcing, steps=2 * steps)
  )(start, forcing)
  for name, field in runs['continued'].items():
    with test.subTest(f'carries_the_history_of_{name}'):
      _assert_close(test, field, unbroken[name], steps=2 * steps)

  def observed_mean(tendencies):
    state = stepper.interval(start, forcing, steps=steps, tendencies=tendencies)
    return sum(
        jnp.mean(jnp.asarray(field.data))
        for field in stepper.prognostic_values(state).values()
    )

  gradients = jax.jit(jax.grad(observed_mean))(dict(tendencies))
  leaves = jax.tree.leaves(gradients)
  test.assertTrue(all(np.all(np.isfinite(leaf)) for leaf in leaves))
  test.assertTrue(any(np.any(leaf != 0.0) for leaf in leaves))

  dropped = sorted(forcing)[0]
  with test.assertRaisesRegex(ValueError, dropped):
    stepper.interval(
        start,
        {name: field for name, field in forcing.items() if name != dropped},
        steps=steps,
    )
  with test.assertRaisesRegex(ValueError, 'no tendency of'):
    stepper.interval(
        start,
        forcing,
        steps=steps,
        tendencies={'not_an_input': next(iter(tendencies.values()))},
    )
  elsewhere = cx.SizedAxis('elsewhere', 2)
  misplaced = cx.field(jnp.zeros(elsewhere.shape), elsewhere)
  held, forced = sorted(tendencies)[0], sorted(forcing)[0]
  refused = {
      'tendency': (forcing, {held: misplaced}),
      'surface forcing': (dict(forcing) | {forced: misplaced}, None),
  }
  for kind, (given_forcing, given_tendencies) in refused.items():
    with test.subTest(f'refuses_a_misplaced_{kind}'):
      with test.assertRaisesRegex(ValueError, f'the {kind} of .* is on'):
        stepper.interval(
            start,
            given_forcing,
            steps=steps,
            tendencies=given_tendencies,
        )


def _in_another_dtype(fields: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
  """`fields` in bfloat16, a dtype no stepper keeps its state in."""
  return {
      name: cx.field(
          jnp.asarray(field.data, jnp.bfloat16), cx.get_coordinate(field)
      )
      for name, field in fields.items()
  }


def _assert_close(
    test: unittest.TestCase, field: cx.Field, expected: cx.Field, steps: int
) -> None:
  """Asserts `field` is `expected` to the rounding of `steps` steps.

  Programs compiled apart may round each step's few operations differently, by
  an ulp or so of the field's dtype; this allows four per step, of the field's
  largest value. Other dtypes, such as a flag's, must be equal.

  Args:
    test: the test case to assert with.
    field: the field to check.
    expected: the field it should be.
    steps: the steps that made each.
  """
  actual, wanted = np.asarray(field.data), np.asarray(expected.data)
  if np.issubdtype(actual.dtype, np.floating):
    rounding = 4 * steps * float(np.finfo(actual.dtype).eps)
    largest = float(np.max(np.abs(wanted), initial=0.0))
    np.testing.assert_allclose(actual, wanted, rtol=0, atol=rounding * largest)
  else:
    test.assertTrue(np.array_equal(actual, wanted))


def _assert_like(
    test: unittest.TestCase,
    state: Mapping[str, cx.Field],
    start: Mapping[str, cx.Field],
) -> None:
  """Asserts `state` has the fields of `start`, on its coordinates and dtypes."""
  test.assertEqual(set(state), set(start))
  for name, field in state.items():
    test.assertEqual(
        cx.get_coordinate(field), cx.get_coordinate(start[name]), msg=name
    )
    test.assertEqual(field.dtype, start[name].dtype, msg=name)
