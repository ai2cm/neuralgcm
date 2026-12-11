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
    observed = stepper.observe(stepper.cold_start(inputs))
    np.testing.assert_array_equal(observed['sea_surface_height'].data, 0.0)

  def test_refuses_a_step_that_is_not_a_positive_time(self):
    with self.assertRaisesRegex(ValueError, 'positive time'):
      light_stepper.LightStepper(
          testing.some_nodes(), elements=8, levels=3, dt=0.0
      )


if __name__ == '__main__':
  absltest.main()
