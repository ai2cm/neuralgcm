"""The light stepper keeps the stepper's contract."""

from absl.testing import absltest
import coordax as cx
import jax.numpy as jnp
from neuralgcm.ocean import light_stepper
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
    observed = stepper.prognostic_values(stepper.cold_start(inputs))
    np.testing.assert_array_equal(observed['sea_surface_height'].data, 0.0)

  def test_the_first_step_after_a_cold_start_takes_no_drag(self):
    # below the top layer only drag moves the velocity, by DRAG * dt of it a
    # step; the first step after a cold start leaves it be, and clears the flag
    stepper = testing.light_stepper()
    start = stepper.cold_start(testing.ocean_inputs(stepper)[testing.OCEAN_KEY])
    forcing = testing.forcing_of_hour(stepper, 0)
    afresh = stepper.interval(start, forcing, steps=1)
    not_first = cx.field(jnp.asarray(False))
    continuing = start | {light_stepper.FIRST_STEP: not_first}
    dragged = stepper.interval(continuing, forcing, steps=1)
    below = np.asarray(start['u_velocity'].data)[:, 1:]
    np.testing.assert_array_equal(
        np.asarray(afresh['u_velocity'].data)[:, 1:], below
    )
    np.testing.assert_allclose(
        np.asarray(dragged['u_velocity'].data)[:, 1:],
        below * (1.0 - light_stepper.DRAG * stepper.dt),
        rtol=4 * np.finfo(np.float32).eps,
    )
    for state in (afresh, dragged):
      self.assertFalse(state[light_stepper.FIRST_STEP].data)

  def test_refuses_a_step_that_is_not_a_positive_time(self):
    with self.assertRaisesRegex(ValueError, 'positive time'):
      light_stepper.LightStepper(
          testing.some_nodes(), elements=8, levels=3, dt=0.0
      )


if __name__ == '__main__':
  absltest.main()
