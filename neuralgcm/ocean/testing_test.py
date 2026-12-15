"""The light stepper of `testing` keeps the stepper's contract."""

from absl.testing import absltest
import coordax as cx
import jax.numpy as jnp
from neuralgcm.ocean import testing
import numpy as np


class LightStepperTest(absltest.TestCase):

  def test_keeps_the_interval_contract(self):
    stepper = testing.light_stepper()
    tendencies = {
        name: cx.field(jnp.full(coordinate.shape, 1e-5), coordinate)
        for name, coordinate in stepper.tendency_coordinates.items()
    }
    testing.check_interval_contract(
        self,
        stepper,
        testing.ocean_inputs(stepper)[testing.OCEAN_KEY],
        testing.forcing_of_hour(stepper, 0),
        testing.forcing_of_hour(stepper, 1),
        tendencies,
    )

  def test_a_cold_start_without_a_sea_surface_height_is_flat(self):
    stepper = testing.light_stepper()
    inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
    inputs.pop('sea_surface_height')
    values = stepper.prognostic_values(stepper.cold_start(inputs))
    np.testing.assert_array_equal(values['sea_surface_height'].data, 0.0)

  def test_a_first_step_takes_neither_drag_nor_history(self):
    # from a state a step in, whose history is no longer the state itself, a
    # step marked first and one that is not, each worked out by hand from the
    # stepper's docstring: the top layer's temperature relaxes toward the air
    # (AIR_RATE) and, unless first, carries on MEMORY of its last change;
    # below the top, only drag moves the velocity, unless first
    stepper = testing.light_stepper()
    start = stepper.cold_start(testing.ocean_inputs(stepper)[testing.OCEAN_KEY])
    forcing = testing.forcing_of_hour(stepper, 0)
    one_in = stepper.interval(start, forcing, steps=1)

    def marked(first):
      return one_in | {testing.FIRST_STEP: cx.field(jnp.asarray(first))}

    seconds = stepper.dt / np.timedelta64(1, 's')
    air = np.asarray(forcing['air_temperature'].data, np.float64)
    top = np.asarray(one_in['temperature'].data, np.float64)[:, 0]
    last_change = (
        top - np.asarray(one_in['previous_temperature'].data, np.float64)[:, 0]
    )
    self.assertTrue(np.all(last_change != 0.0))
    relaxed = top + seconds * testing.AIR_RATE * (air - top)
    below = np.asarray(one_in['u_velocity'].data, np.float64)[:, 1:]
    expected = {
        True: (relaxed, below),
        False: (
            relaxed + testing.MEMORY * last_change,
            below * (1.0 - testing.DRAG * seconds),
        ),
    }
    float32 = 4 * np.finfo(np.float32).eps
    for first, (temperature, velocity) in expected.items():
      with self.subTest(first=first):
        stepped = stepper.interval(marked(first), forcing, steps=1)
        np.testing.assert_allclose(
            np.asarray(stepped['temperature'].data)[:, 0],
            temperature,
            rtol=float32,
        )
        np.testing.assert_allclose(
            np.asarray(stepped['u_velocity'].data)[:, 1:],
            velocity,
            rtol=float32,
        )
        self.assertFalse(stepped[testing.FIRST_STEP].data)

  def test_refuses_a_step_that_is_not_a_positive_time(self):
    with self.assertRaisesRegex(ValueError, 'positive time'):
      testing.LightStepper(
          testing.some_nodes(),
          elements=8,
          levels=3,
          dt=np.timedelta64(0, 's'),
      )


if __name__ == '__main__':
  absltest.main()
