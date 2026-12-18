"""What the ocean model hands its stepper and when, on the light stepper.

These hold of any stepper that keeps the interval's contract
(`testing.check_interval_contract`).
"""

import logging
import unittest

from absl.testing import absltest
import coordax as cx
import jax
import jax.numpy as jnp
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import model as model_lib
from neuralgcm.ocean import testing
import numpy as np
from terrax.core import coordinates as terrax_coordinates
from terrax.core import data_specs
from terrax.core import api
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units


def _started(stepper, **inputs) -> model_lib.OceanModel:
  """An ocean on `stepper` under the hourly air, started from `inputs`."""
  ocean = testing.ocean_model(stepper)
  ocean.update_dynamic_inputs(testing.air_inputs(stepper))
  ocean.assimilate(testing.ocean_inputs(stepper, **inputs))
  return ocean


def _observed(ocean: model_lib.OceanModel, name: str) -> np.ndarray:
  """The ocean's `name` as its data key's operator serves it."""
  coordinate = cx.get_coordinate(ocean.prognostic_values()[name])
  query: typing.Queries = {testing.OCEAN_KEY: {name: coordinate}}
  return np.asarray(ocean.observe(query)[testing.OCEAN_KEY][name].data)


_HOUR = np.timedelta64(1, 'h')


def _surface_query(stepper) -> typing.Queries:
  """A query of the sea-surface temperature on the stepper's nodes."""
  return {testing.OCEAN_KEY: {'sea_surface_temperature': stepper.nodes}}


def _surface_temperatures(trajectory) -> np.ndarray:
  """The sea-surface temperatures of a trajectory of `_surface_query`."""
  return np.asarray(
      trajectory[testing.OCEAN_KEY]['sea_surface_temperature'].data
  )


def _rounding(ocean: model_lib.OceanModel, advances: int) -> float:
  """The relative difference rounding allows between programs compiled apart.

  Each step's few operations may round apart by an ulp or so; this allows four
  float32 ulps per step taken over `advances`.

  Args:
    ocean: the ocean advanced.
    advances: the advances taken.
  """
  steps = advances * ocean.steps_per_advance
  return 4 * steps * float(np.finfo(np.float32).eps)


def _assimilation_warnings(
    test: unittest.TestCase, inputs: typing.Observation
) -> list[str]:
  """The warnings about the ocean inputs an ocean logs as it assimilates."""
  ocean = testing.ocean_model(testing.light_stepper())
  with test.assertLogs(level='WARNING') as logs:
    logging.warning('assimilating')  # assertLogs fails if nothing logs
    ocean.assimilate(inputs)
  return [line for line in logs.output if 'ocean inputs' in line]


def _stacked(fields: list[cx.Field], axis: cx.Coordinate) -> cx.Field:
  """`fields`, times among them, stacked along a new leading `axis`."""
  data = jax.tree.map(
      lambda *arrays: jnp.stack(arrays), *(field.data for field in fields)
  )
  return cx.field(data, axis, *cx.get_coordinate(fields[0]).axes)


def _batched(samples: list[dict], batch: cx.Coordinate) -> dict:
  """The samples' fields, their times among them, stacked along `batch`."""
  return {
      key: {
          name: _stacked([sample[key][name] for sample in samples], batch)
          for name in samples[0][key]
      }
      for key in samples[0]
  }


class AssimilateTest(absltest.TestCase):

  def test_round_trips_the_start(self):
    stepper = testing.light_stepper()
    ocean = _started(stepper)
    inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
    for name in stepper.input_coordinates:
      with self.subTest(name):
        np.testing.assert_array_equal(_observed(ocean, name), inputs[name].data)
    self.assertEqual(
        ocean.prognostic_values()['time'].data, inputs['time'].data
    )

  def test_starts_from_the_zero_lead(self):
    # as terrax's trainer hands the start of a sample: each input over leads
    # of -1, 0 and 1 hours, only the zero lead of which is the start
    stepper = testing.light_stepper()
    inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
    leads = terrax_coordinates.TimeDelta(
        np.array([-1, 0, 1]) * np.timedelta64(1, 'h')
    )
    with_leads = {
        name: _stacked(
            [field] * 3
            if name == 'time'
            else [field - 1.0, field, field + 1.0],
            leads,
        )
        for name, field in inputs.items()
    }
    ocean = testing.ocean_model(stepper)
    ocean.assimilate({testing.OCEAN_KEY: with_leads})
    np.testing.assert_array_equal(
        _observed(ocean, 'temperature'), inputs['temperature'].data
    )

  def test_refuses_inputs_it_cannot_start_from(self):
    stepper = testing.light_stepper()
    inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
    misplaced = cx.field(
        inputs['salinity'].data[:, 0], stepper.nodes
    )  # on the nodes alone, not their layers
    cases = {
        'salinity': {k: v for k, v in inputs.items() if k != 'salinity'},
        'time': {k: v for k, v in inputs.items() if k != 'time'},
        'is on': inputs | {'salinity': misplaced},
    }
    for message, given in cases.items():
      with self.subTest(message):
        with self.assertRaisesRegex(ValueError, message):
          testing.ocean_model(stepper).assimilate({testing.OCEAN_KEY: given})
    with self.assertRaisesRegex(ValueError, 'no ocean inputs'):
      testing.ocean_model(stepper).assimilate({'elsewhere': inputs})

  def test_ignores_inputs_it_does_not_take(self):
    stepper = testing.light_stepper()
    inputs = testing.ocean_inputs(stepper)
    inputs[testing.OCEAN_KEY]['chlorophyll'] = cx.field(
        jnp.ones(stepper.nodes.shape), stepper.nodes
    )
    ocean = testing.ocean_model(stepper)
    ocean.assimilate(inputs)
    self.assertNotIn('chlorophyll', ocean.prognostic_values())

  def test_warns_of_the_inputs_it_defaults(self):
    # a misspelt optional input is ignored and its default taken, which the
    # warning shows by naming both
    stepper = testing.light_stepper()
    inputs = testing.ocean_inputs(stepper)
    ocean_inputs = inputs[testing.OCEAN_KEY]
    ocean_inputs['sea_surface_heigth'] = ocean_inputs.pop('sea_surface_height')
    (warning,) = _assimilation_warnings(self, inputs)
    self.assertIn("['sea_surface_height']", warning)
    self.assertIn("['sea_surface_heigth']", warning)
    complete = testing.ocean_inputs(stepper)
    self.assertEmpty(_assimilation_warnings(self, complete))

  def test_an_ocean_never_assimilated_shows_it(self):
    ocean = testing.ocean_model(testing.light_stepper())
    self.assertTrue(np.all(np.isnan(_observed(ocean, 'temperature'))))

  def test_inputs_spec_takes_the_stepper_inputs_and_the_time(self):
    stepper = testing.light_stepper()
    spec = testing.ocean_model(stepper).inputs_spec[testing.OCEAN_KEY]
    self.assertEqual(set(spec), set(stepper.input_coordinates) | {'time'})
    optional = {
        name
        for name, entry in spec.items()
        if isinstance(entry, data_specs.OptionalSpec)
    }
    self.assertEqual(optional, {'sea_surface_height'})


class AdvanceTest(absltest.TestCase):

  def test_steps_under_the_air_of_each_hour_from_the_state_it_holds(self):
    # each advance is one interval from the state the last one left, which
    # carries the stepper's history, under the air of the hour it starts at
    stepper = testing.light_stepper()
    ocean = _started(stepper)

    def interval(state, hour):
      return stepper.interval(
          state,
          testing.forcing_of_hour(stepper, hour),
          steps=ocean.steps_per_advance,
      )

    first_hour = interval(ocean.state.get_value(), 0)
    ocean.advance()
    np.testing.assert_array_equal(
        _observed(ocean, 'temperature'), first_hour['temperature'].data
    )
    second_hour = interval(first_hour, 1)
    ocean.advance()
    np.testing.assert_array_equal(
        _observed(ocean, 'temperature'), second_hour['temperature'].data
    )
    expected_time = testing.start_time(2).data
    self.assertEqual(ocean.prognostic_values()['time'].data, expected_time)

  def test_batches_as_the_trainer_does(self):
    # terrax's trainer batches the simulation variables and dynamic inputs,
    # then assimilates and advances every sample at once. The second sample
    # starts 2 K warmer an hour later, under air whose record of that hour is
    # neither its own first record nor the first sample's record of that
    # hour, so reading another time or air shows.
    stepper = testing.light_stepper()
    airs = [
        testing.air_inputs(stepper),
        testing.air_inputs(stepper, (298.0, 268.0, 288.0)),
    ]
    starts = [
        testing.ocean_inputs(stepper),
        testing.ocean_inputs(stepper, hours=1, warmer=2.0),
    ]
    alone = []
    for air, start in zip(airs, starts):
      ocean = testing.ocean_model(stepper)
      ocean.update_dynamic_inputs(air)
      ocean.assimilate(start)
      ocean.advance()
      alone.append(_observed(ocean, 'sea_surface_temperature'))
    batch = cx.SizedAxis('batch', 2)
    batched = testing.ocean_model(stepper).to_vectorized(
        {typing.SimulationVariable: batch, typing.DynamicInput: batch}
    )
    batched.update_dynamic_inputs(_batched(airs, batch))
    batched.assimilate(_batched(starts, batch))
    batched.advance()
    seen = batched.observe(_surface_query(stepper))[testing.OCEAN_KEY][
        'sea_surface_temperature'
    ]
    self.assertEqual(seen.dims, ('batch', coordinates.NODES))
    np.testing.assert_array_equal(np.asarray(seen.data), np.stack(alone))
    self.assertFalse(np.array_equal(alone[0], alone[1]))

  def test_refuses_a_forcing_it_cannot_hold(self):
    stepper = testing.light_stepper()
    record = testing.forcing_of_hour(stepper, 0)
    cases = {
        'serves no u_wind': {k: v for k, v in record.items() if k != 'u_wind'},
        'serves u_wind on': (
            record | {'u_wind': cx.field(jnp.zeros(4), cx.SizedAxis('x', 4))}
        ),
    }
    for message, served in cases.items():
      with self.subTest(message):
        ocean = model_lib.OceanModel(
            stepper=stepper,
            model_timestep=_HOUR,
            forcing=transforms.PrescribedFields(served),
            data_key=testing.OCEAN_KEY,
        )
        ocean.assimilate(testing.ocean_inputs(stepper))
        with self.assertRaisesRegex(ValueError, message):
          ocean.advance()


class InferenceTest(absltest.TestCase):
  """The ocean forecasts through terrax's inference API, as it is deployed."""

  def test_a_forecast_matches_the_ocean_advanced_by_hand(self):
    stepper = testing.light_stepper()
    inference = api.InferenceModel.from_model_api(testing.ocean_model(stepper))
    _, trajectory = api.forecast_steps(
        inference,
        inputs=testing.ocean_inputs(stepper),
        queries=_surface_query(stepper),
        timedelta=_HOUR,
        steps=3,
        dynamic_inputs=testing.air_inputs(stepper),
    )
    seen = trajectory[testing.OCEAN_KEY]['sea_surface_temperature']
    self.assertEqual(seen.dims, ('timedelta', coordinates.NODES))
    by_hand = _started(stepper)
    expected = []
    for _ in range(3):
      by_hand.advance()
      expected.append(_observed(by_hand, 'sea_surface_temperature'))
    np.testing.assert_allclose(
        _surface_temperatures(trajectory),
        np.stack(expected),
        rtol=_rounding(by_hand, 3),
    )

  def test_a_warm_restart_continues_the_forecast(self):
    # the simulation state carries the stepper's history, its first-step flag
    # among it, so a forecast resumed from it continues as one unbroken; a
    # cold start from the values it shows would not
    stepper = testing.light_stepper()
    inference = api.InferenceModel.from_model_api(testing.ocean_model(stepper))
    air = testing.air_inputs(stepper)

    def forecast(inputs, steps):
      return api.forecast_steps(
          inference,
          inputs=inputs,
          queries=_surface_query(stepper),
          timedelta=_HOUR,
          steps=steps,
          dynamic_inputs=air,
      )

    _, unbroken = forecast(testing.ocean_inputs(stepper), 3)
    an_hour_in, _ = forecast(testing.ocean_inputs(stepper), 1)
    _, resumed = api.unroll_from_advance(
        inference,
        an_hour_in,
        _surface_query(stepper),
        timedelta=_HOUR,
        steps=2,
        dynamic_inputs=air,
    )
    rounding = _rounding(testing.ocean_model(stepper), 2)
    expected = _surface_temperatures(unbroken)[1:]
    np.testing.assert_allclose(
        _surface_temperatures(resumed), expected, rtol=rounding
    )
    shown = _started(stepper)
    shown.advance()
    _, cold = forecast({testing.OCEAN_KEY: shown.prognostic_values()}, 2)
    self.assertFalse(
        np.allclose(_surface_temperatures(cold), expected, rtol=rounding)
    )


class ConfigurationTest(absltest.TestCase):

  def test_an_advance_is_a_whole_number_of_steps(self):
    stepper = testing.light_stepper()  # 600 s steps
    for minutes, steps in ((120, 12), (30, 3)):
      with self.subTest(f'{minutes}_minutes'):
        advance = np.timedelta64(minutes, 'm')
        ocean = testing.ocean_model(stepper, advance)
        self.assertEqual(ocean.steps_per_advance, steps)
    for minutes in (0, 15):
      with self.subTest(f'refuses_{minutes}_minutes'):
        with self.assertRaisesRegex(ValueError, 'positive multiple'):
          testing.ocean_model(stepper, np.timedelta64(minutes, 'm'))

  def test_refuses_units_other_than_si(self):
    stepper = testing.light_stepper()
    with self.assertRaisesRegex(ValueError, 'SI units'):
      model_lib.OceanModel(
          stepper=stepper,
          model_timestep=_HOUR,
          forcing=model_lib.forcing_from_dynamic_inputs(
              stepper, testing.AIR_KEY
          ),
          sim_units=units.DEFAULT_UNITS,
      )

  def test_refuses_values_without_units(self):
    stepper = testing.light_stepper()
    with self.assertRaisesRegex(ValueError, 'no units of'):
      model_lib.OceanModel(
          stepper=stepper,
          model_timestep=_HOUR,
          forcing=model_lib.forcing_from_dynamic_inputs(
              stepper, testing.AIR_KEY
          ),
          units_mapping={'temperature': 'kelvin'},
      )


if __name__ == '__main__':
  absltest.main()
