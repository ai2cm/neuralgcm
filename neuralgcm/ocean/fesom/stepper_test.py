"""fesom-jax's ocean physics as an OceanStepper, on fesom-jax's pi mesh."""

import functools

from absl.testing import absltest
import coordax as cx
from fesom_jax import config as fesom_config
from fesom_jax import mesh as fesom_mesh
from fesom_jax import rotation
from fesom_jax import ssh as fesom_ssh
from fesom_jax import step as fesom_step
from fesom_jax import surface_forcing
from fesom_jax import tke as fesom_tke
import jax
import jax.numpy as jnp
from neuralgcm.ocean import testing
from neuralgcm.ocean.fesom import stepper as stepper_lib
import numpy as np

STEPS = 2
# one ulp of a float64 near one
_EPS = float(np.finfo(np.float64).eps)
# The rounding (ulps of the value's scale) of a cold start's way in and back
# out: kelvin to Celsius and back, two rounded sums; for the velocity, a
# rotation into the rotated frame and back, each a few rounded products and
# sums of both components, of the size of the speed.
_ROUND_TRIP = {
    'temperature': 4,
    'salinity': 0,
    'u_velocity': 16,
    'v_velocity': 16,
}


@functools.cache
def _pi_stepper() -> stepper_lib.FesomStepper:
  """A stepper on fesom-jax's pi mesh, with its default step of 30 minutes."""
  return stepper_lib.FesomStepper(fesom_mesh.load_mesh())


def _ocean(stepper: stepper_lib.FesomStepper) -> dict[str, cx.Field]:
  """`testing.ocean_inputs`' ocean, as the stepper's inputs, without a time."""
  inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
  return {name: inputs[name] for name in stepper.input_coordinates}


def _air(
    stepper: stepper_lib.FesomStepper, other: bool = False
) -> dict[str, cx.Field]:
  """A record of the near-surface air, varying from node to node.

  The air is below freezing toward the poles and above it in the tropics, so
  that precipitation falls as both rain and snow, and the wind blows mostly
  northward, so that an unrotated or swapped component shows.

  Args:
    stepper: the stepper the air forces.
    other: whether to give another record, unlike the first in every field.
  """
  latitude = np.deg2rad(stepper.nodes.latitude)
  longitude = np.deg2rad(stepper.nodes.longitude)
  air = {
      'air_temperature': 263.0 + 30.0 * np.cos(latitude),
      'specific_humidity': 0.002 + 0.012 * np.cos(latitude) ** 2,
      'u_wind': 2.0 + np.sin(longitude),
      'v_wind': 7.0 + np.cos(longitude),
      'downward_shortwave': 100.0 + 150.0 * np.cos(latitude),
      'downward_longwave': 280.0 + 70.0 * np.cos(latitude),
      'precipitation': 1e-5 * (2.0 + np.sin(2.0 * longitude)),
  }
  if other:
    air = {
        'air_temperature': air['air_temperature'] + 10.0,
        'specific_humidity': 1.5 * air['specific_humidity'],
        'u_wind': -air['u_wind'],
        'v_wind': -air['v_wind'],
        'downward_shortwave': 2.0 * air['downward_shortwave'],
        'downward_longwave': air['downward_longwave'] + 40.0,
        'precipitation': 3.0 * air['precipitation'],
    }
  return {
      name: cx.field(jnp.asarray(values, jnp.float32), stepper.nodes)
      for name, values in air.items()
  }


def _tendencies(stepper: stepper_lib.FesomStepper) -> dict[str, cx.Field]:
  """Tendencies of each input it takes, largest in the upper layers.

  Warming toward the tropics, freshening to the east, and an acceleration to
  the north-east, all strong enough to show over a few steps.
  """
  coordinates = stepper.tendency_coordinates
  upper = np.exp(-np.arange(stepper.levels.shape[0]) / 6.0)
  latitude = np.deg2rad(stepper.nodes.latitude)[:, None]
  longitude = np.deg2rad(stepper.nodes.longitude)[:, None]
  elements = np.ones(stepper.elements.shape + (1,))
  rates = {
      'temperature': 1e-5 * np.cos(latitude) * upper,
      'salinity': -1e-6 * np.sin(longitude) * upper,
      'u_velocity': 1e-6 * elements * upper,
      'v_velocity': 2e-6 * elements * upper,
  }
  return {
      name: cx.field(jnp.asarray(values, jnp.float32), coordinates[name])
      for name, values in rates.items()
  }


def _in_fesom_jaxs_units(
    air: dict[str, jax.Array], rates: dict[str, jax.Array], mesh
) -> tuple[dict[str, jax.Array], fesom_step.HeldTendencies]:
  """`air` and tendency `rates` as fesom-jax takes them, by their units.

  The air temperature in degrees Celsius, the wind and the acceleration in
  the mesh's rotated frame, and the precipitation in m/s of water (1000
  kg/m^3), as snow where the air is below freezing and as rain elsewhere; a
  kelvin and a degree Celsius are the same size, so their rates are equal.
  The air is the fields of fesom-jax's record but its salinity restoring
  target, with FESOM2's constant chlorophyll.
  """
  celsius = air['air_temperature'] - 273.15
  u_air, v_air = rotation.to_model_frame(
      air['u_wind'], air['v_wind'], rotation.node_frame(mesh)
  )
  water = air['precipitation'] / 1000.0
  forcing = dict(
      Tair=celsius,
      u_air=u_air,
      v_air=v_air,
      prec_rain=jnp.where(celsius < 0.0, 0.0, water),
      prec_snow=jnp.where(celsius < 0.0, water, 0.0),
      shum=air['specific_humidity'],
      shortwave=air['downward_shortwave'],
      longwave=air['downward_longwave'],
      chl=jnp.full_like(celsius, fesom_config.CHL_CONST),
  )
  if not rates:
    return forcing, fesom_step.HeldTendencies()
  u, v = rotation.to_model_frame(
      rates['u_velocity'],
      rates['v_velocity'],
      rotation.element_frame(mesh),
      axis=0,
  )
  held = fesom_step.HeldTendencies(
      T=rates['temperature'], S=rates['salinity'], uv=jnp.stack([u, v], -1)
  )
  return forcing, held


class FesomStepperTest(absltest.TestCase):

  def test_keeps_the_interval_contract(self):
    stepper = _pi_stepper()
    testing.check_interval_contract(
        self,
        stepper,
        _ocean(stepper),
        _air(stepper),
        _air(stepper, other=True),
        _tendencies(stepper),
    )

  def test_a_cold_start_holds_its_inputs_in_fesom_jaxs_units_and_frame(self):
    stepper = _pi_stepper()
    mesh = stepper.mesh
    inputs = _ocean(stepper)
    ocean = stepper.as_fesom_state(stepper.cold_start(inputs))
    wet = np.asarray(mesh.node_layer_mask, bool)
    wet_elements = np.asarray(mesh.elem_layer_mask, bool)
    given = {
        name: np.asarray(field.data, np.float64)
        for name, field in inputs.items()
    }
    self.assertTrue(np.any(~wet) and np.any(~wet_elements))
    np.testing.assert_array_equal(
        np.asarray(ocean.T)[wet], (given['temperature'] - 273.15)[wet]
    )
    np.testing.assert_array_equal(
        np.asarray(ocean.S)[wet], given['salinity'][wet]
    )
    u, v = rotation.to_model_frame(
        given['u_velocity'],
        given['v_velocity'],
        rotation.element_frame(mesh),
        axis=0,
    )
    np.testing.assert_array_equal(
        np.asarray(ocean.uv[..., 0])[wet_elements], u[wet_elements]
    )
    np.testing.assert_array_equal(
        np.asarray(ocean.uv[..., 1])[wet_elements], v[wet_elements]
    )
    np.testing.assert_array_equal(ocean.eta_n, given['sea_surface_height'])
    # dry cells hold nothing, as fesom-jax's own
    for name, values, mask in (
        ('T', ocean.T, wet),
        ('S', ocean.S, wet),
        ('uv', ocean.uv, wet_elements),
    ):
      np.testing.assert_array_equal(
          np.asarray(values)[~mask], 0.0, err_msg=name
      )

  def test_shows_a_cold_start_as_its_inputs(self):
    stepper = _pi_stepper()
    inputs = _ocean(stepper)
    values = stepper.prognostic_values(stepper.cold_start(inputs))
    wet = np.asarray(stepper.mesh.node_layer_mask, bool)
    wet_elements = np.asarray(stepper.mesh.elem_layer_mask, bool)
    given = {
        name: np.asarray(field.data, np.float64)
        for name, field in inputs.items()
    }
    speed = np.max(np.hypot(given['u_velocity'], given['v_velocity']))
    scale = {
        'temperature': np.max(given['temperature']),
        'salinity': np.max(given['salinity']),
        'u_velocity': speed,
        'v_velocity': speed,
    }
    for name, mask in (
        ('temperature', wet),
        ('salinity', wet),
        ('u_velocity', wet_elements),
        ('v_velocity', wet_elements),
    ):
      given = np.asarray(inputs[name].data, np.float64)
      shown = np.asarray(values[name].data)
      np.testing.assert_allclose(
          shown[mask],
          given[mask],
          rtol=0,
          atol=_ROUND_TRIP[name] * _EPS * scale[name],
          err_msg=name,
      )
    np.testing.assert_array_equal(
        values['sea_surface_height'].data, inputs['sea_surface_height'].data
    )
    for surface, name in (
        ('sea_surface_temperature', 'temperature'),
        ('sea_surface_salinity', 'salinity'),
    ):
      np.testing.assert_array_equal(
          values[surface].data, np.asarray(values[name].data)[:, 0]
      )

  def test_steps_as_fesom_jax_steps(self):
    stepper = _pi_stepper()
    mesh = stepper.mesh
    start = stepper.cold_start(_ocean(stepper))
    air = _air(stepper)
    seconds = 1800.0
    operator = fesom_ssh.build_ssh_operator(mesh, dt=seconds)
    zero = np.zeros(mesh.nod2D)
    # with no river runoff and no static sea ice
    static = surface_forcing._static_from_mesh(mesh, zero, zero)  # pylint: disable=protected-access

    def fesom_jax_interval(ocean, air, rates):
      # fesom-jax's step called directly, under the air in its units and
      # frame, with no runoff, no static sea ice, and no salinity restoring:
      # the target is the surface salinity each step starts from
      forcing, held = _in_fesom_jaxs_units(air, rates, mesh)

      def one_step(ocean, first):
        ocean = fesom_step.step(
            ocean,
            mesh,
            operator,
            jnp.zeros((mesh.elem2D, 2)),
            dt=seconds,
            is_first_step=first,
            step_forcing=surface_forcing.StepForcing(
                **forcing, Ssurf_month=ocean.S[:, 0]
            ),
            forcing_static=static,
            tke_cfg=fesom_tke.TkeConfig(),
            tendencies=held,
        )
        return ocean, None

      # only the first step is the Adams-Bashforth first step
      return jax.lax.scan(one_step, ocean, np.arange(STEPS) == 0)[0]

    for name, tendencies in (
        ('under_the_air', {}),
        ('holding_tendencies', _tendencies(stepper)),
    ):
      with self.subTest(name):
        stepped = jax.jit(
            lambda state, air, held: stepper.interval(
                state, air, steps=STEPS, tendencies=held
            )
        )(start, air, tendencies)
        # one program, as the stepper's, given the values the stepper is: XLA
        # may round a step compiled alone, or one folding its inputs in as
        # constants, otherwise
        expected = jax.jit(fesom_jax_interval)(
            stepper.as_fesom_state(start),
            {
                key: jnp.asarray(field.data, jnp.float64)
                for key, field in air.items()
            },
            {
                key: jnp.asarray(field.data, jnp.float64)
                for key, field in tendencies.items()
            },
        )
        stepped = stepper.as_fesom_state(stepped)
        for key in ('T', 'S', 'uv', 'eta_n', 'tke', 'Kv'):
          np.testing.assert_array_equal(
              getattr(stepped, key), getattr(expected, key), err_msg=key
          )

  def test_refuses_a_step_that_is_not_whole_seconds(self):
    mesh = fesom_mesh.load_mesh()
    for dt in (np.timedelta64(0, 's'), np.timedelta64(1500, 'ms')):
      with self.subTest(str(dt)):
        with self.assertRaisesRegex(ValueError, 'whole number of seconds'):
          stepper_lib.FesomStepper(mesh, dt=dt)

  def test_refuses_to_build_without_64_bit_mode(self):
    mesh = fesom_mesh.load_mesh()
    with jax.enable_x64(False):
      with self.assertRaisesRegex(RuntimeError, '64-bit'):
        stepper_lib.FesomStepper(mesh)


class OceanModelTest(absltest.TestCase):

  def test_an_ocean_under_warmer_air_ends_warmer_at_the_surface(self):
    stepper = _pi_stepper()

    def surface_after_an_hour(air_temperature: float) -> np.ndarray:
      ocean = testing.ocean_model(stepper)
      ocean.update_dynamic_inputs(
          testing.air_inputs(stepper, (air_temperature,))
      )
      ocean.assimilate(testing.ocean_inputs(stepper))
      ocean.advance()
      return np.asarray(
          ocean.prognostic_values()['sea_surface_temperature'].data
      )

    colder = surface_after_an_hour(268.0)
    warmer = surface_after_an_hour(308.0)
    self.assertTrue(np.all(np.isfinite(colder)) and np.all(np.isfinite(warmer)))
    # the bulk formulae's sensible heat flux grows with the air's temperature;
    # node by node, the currents the heating changes move the surface too
    self.assertGreater(np.mean(warmer), np.mean(colder))


if __name__ == '__main__':
  absltest.main()
