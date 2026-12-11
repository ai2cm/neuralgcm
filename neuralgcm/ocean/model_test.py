"""What the ocean model hands its stepper and when, on the light stepper.

These hold of any stepper that keeps the interval's contract
(`testing.check_interval_contract`).
"""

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

  def test_steps_under_the_air_of_each_hour_taking_the_first_step_once(self):
    # the first advance after assimilate starts afresh, and the next
    # continues; each holds the air of the hour it starts at
    stepper = testing.light_stepper()
    ocean = _started(stepper)
    steps = ocean.steps_per_advance

    def interval(state, hour, first):
      return stepper.interval(
          state,
          testing.forcing_of_hour(stepper, hour),
          first=jnp.asarray(first),
          steps=steps,
      )

    start = ocean.state.get_value()
    first_hour = interval(start, 0, first=True)
    ocean.advance()
    np.testing.assert_array_equal(
        _observed(ocean, 'temperature'), first_hour['temperature'].data
    )
    second_hour = interval(first_hour, 1, first=False)
    first_again = interval(first_hour, 1, first=True)
    ocean.advance()
    advanced = _observed(ocean, 'temperature')
    np.testing.assert_array_equal(advanced, second_hour['temperature'].data)
    # the flag matters: taking the first step again would differ
    self.assertFalse(
        np.array_equal(advanced, np.asarray(first_again['temperature'].data))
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
    query: typing.Queries = {
        testing.OCEAN_KEY: {'sea_surface_temperature': stepper.nodes}
    }
    seen = batched.observe(query)[testing.OCEAN_KEY]['sea_surface_temperature']
    self.assertEqual(seen.dims, ('batch', coordinates.NODES))
    np.testing.assert_array_equal(np.asarray(seen.data), np.stack(alone))
    self.assertFalse(np.array_equal(alone[0], alone[1]))

  def test_refuses_a_forcing_it_cannot_hold(self):
    stepper = testing.light_stepper()
    record = testing.forcing_of_hour(stepper, 0)
    cases = {
        'serves no u_wind': {k: v for k, v in record.items() if k != 'u_wind'},
        'serves u_wind on': record | {
            'u_wind': cx.field(jnp.zeros(4), cx.SizedAxis('x', 4))
        },
    }
    for message, served in cases.items():
      with self.subTest(message):
        ocean = model_lib.OceanModel(
            stepper=stepper,
            forcing=transforms.PrescribedFields(served),
            data_key=testing.OCEAN_KEY,
        )
        ocean.assimilate(testing.ocean_inputs(stepper))
        with self.assertRaisesRegex(ValueError, message):
          ocean.advance()


class ConfigurationTest(absltest.TestCase):

  def test_an_advance_is_a_whole_number_of_steps(self):
    stepper = testing.light_stepper()  # 600 s steps
    self.assertEqual(testing.ocean_model(stepper, 2).steps_per_advance, 12)
    with self.assertRaisesRegex(ValueError, 'at least one hour'):
      testing.ocean_model(stepper, 0)

  def test_refuses_units_other_than_si(self):
    stepper = testing.light_stepper()
    with self.assertRaisesRegex(ValueError, 'SI units'):
      model_lib.OceanModel(
          stepper=stepper,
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
          forcing=model_lib.forcing_from_dynamic_inputs(
              stepper, testing.AIR_KEY
          ),
          units_mapping={'temperature': 'kelvin'},
      )


if __name__ == '__main__':
  absltest.main()
