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

  Each of the stepper's inputs, warmer toward the equator and the surface,
  with a current eastward at the surface.

  Args:
    stepper: the stepper whose inputs these are.
    hours: the hours after `START` the ocean starts at.
    warmer: kelvin added to the temperature.

  Returns:
    The inputs under `OCEAN_KEY`.
  """
  fields = {'time': start_time(hours)}
  for name, coordinate in stepper.input_coordinates.items():
    shape = coordinate.shape
    depth = np.linspace(1.0, 0.5, shape[-1]) if len(shape) > 1 else 1.0
    if name == 'temperature':
      latitude = np.deg2rad(some_nodes(shape[0]).latitude)
      values = 275.0 + warmer + 20.0 * np.cos(latitude)[:, None] * depth
    elif name == 'salinity':
      values = np.full(shape, 35.0)
    elif name == 'u_velocity':
      values = 0.1 * np.ones(shape) * depth
    else:
      values = np.zeros(shape)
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
) -> model_lib.OceanModel:
  """An ocean on `stepper`, forced by the dynamic inputs under `AIR_KEY`."""
  return model_lib.OceanModel(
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

  From a cold start on `inputs`, under `forcing` or `other_forcing`, with
  `tendencies` held or zero, and taking the first step or continuing:

    every interval gives a finite state of the start's fields, coordinates and
      dtypes, as one jitted program, with the flag and tendencies traced;
    each held tendency moves what it is a tendency of;
    the forcing acts: the other forcing gives another state;
    the first step starts afresh: from a state an interval in, an interval
      taking it differs from one continuing;
    the observed values are differentiable with respect to the tendencies,
      with finite gradients not all zero;
    an interval refuses a forcing lacking a field, and a tendency of something
      it holds no tendency of.

  Args:
    test: the test case to assert with.
    stepper: the stepper to check.
    inputs: the inputs the state starts from.
    forcing: one record of the stepper's forcing.
    other_forcing: another record, different enough to change the state.
    tendencies: a tendency of each of `stepper.tendency_coordinates`.
    steps: the steps of each interval.
  """
  start = stepper.cold_start(inputs)
  no_tendencies = jax.tree.map(jnp.zeros_like, dict(tendencies))

  @jax.jit
  def run(state, forcing, first, tendencies):
    return stepper.interval(
        state, forcing, first=first, steps=steps, tendencies=tendencies
    )

  first, then = jnp.asarray(True), jnp.asarray(False)
  stepped = run(start, forcing, first, no_tendencies)
  runs = {
      'stepped': stepped,
      'held': run(start, forcing, first, tendencies),
      'continued': run(stepped, forcing, then, no_tendencies),
      'afresh': run(stepped, forcing, first, no_tendencies),
      'under_other_forcing': run(start, other_forcing, first, no_tendencies),
  }
  for run_name, state in runs.items():
    with test.subTest(run_name):
      test.assertEqual(set(state), set(start))
      for name, field in state.items():
        test.assertEqual(
            cx.get_coordinate(field), cx.get_coordinate(start[name])
        )
        test.assertEqual(field.dtype, start[name].dtype)
        test.assertTrue(np.all(np.isfinite(field.data)), msg=name)

  def differ(one, other, names=None):
    one, other = stepper.observe(one), stepper.observe(other)
    return any(
        not np.array_equal(
            np.asarray(one[name].data), np.asarray(other[name].data)
        )
        for name in (names or one)
    )

  for name in tendencies:
    test.assertTrue(differ(runs['held'], stepped, [name]), msg=name)
  test.assertTrue(differ(runs['under_other_forcing'], stepped))
  test.assertTrue(differ(runs['afresh'], runs['continued']))

  def observed_mean(tendencies):
    state = stepper.interval(
        start, forcing, first=first, steps=steps, tendencies=tendencies
    )
    return sum(
        jnp.mean(jnp.asarray(field.data))
        for field in stepper.observe(state).values()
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
        first=first,
        steps=steps,
    )
  with test.assertRaisesRegex(ValueError, 'no tendency of'):
    stepper.interval(
        start,
        forcing,
        first=first,
        steps=steps,
        tendencies={'not_an_input': next(iter(tendencies.values()))},
    )
