"""fesom-jax's ocean physics as an OceanStepper, on fesom-jax's pi mesh.

The tests run with JAX's 64-bit mode as the package leaves it, off, as a model
the stepper joins would; the stepper sets its own precision.
"""

import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from fesom_jax import config as fesom_config
from fesom_jax import gm as fesom_gm
from fesom_jax import kpp as fesom_kpp
from fesom_jax import mesh as fesom_mesh
from fesom_jax import params as fesom_params
from fesom_jax import precision as fesom_precision
from fesom_jax import rotation
from fesom_jax import ssh as fesom_ssh
from fesom_jax import step as fesom_step
from fesom_jax import surface_forcing
from fesom_jax import tke as fesom_tke
import jax
import jax.numpy as jnp
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import losses
from neuralgcm.ocean import testing
from neuralgcm.ocean.fesom import stepper as stepper_lib
import numpy as np
import pytest

STEPS = 2
PI_MESH = fesom_mesh.DEFAULT_PI_MESH_DIR
_DTYPES = {'single': np.float32, 'double': np.float64}
# Each precision, as the name of a test's case and its argument.
_EACH_PRECISION = parameterized.named_parameters(
    (precision, precision) for precision in stepper_lib.PRECISIONS
)
# FESOM2's single-precision build keeps the layer thicknesses in float64
# (MOD_MESH.F90's WP_full) and everything else in float32.
_FLOAT64_IN_SINGLE = ('hnode', 'hnode_new')
# The rounding (ulps of the value's scale) of a cold start's way in and back
# out: kelvin to Celsius and back, two rounded sums; for the velocity, a
# rotation into the rotated frame and back, each a few rounded products and
# sums of both components and of the frame's sines and cosines, of the size
# of the speed. The inputs are float32, so either precision holds them as
# they are.
_ROUND_TRIP = {
    'temperature': 4,
    'salinity': 0,
    'u_velocity': 16,
    'v_velocity': 16,
}


@functools.cache
def _pi_stepper(
    precision: str, precipitation: str = 'total'
) -> stepper_lib.FesomStepper:
  """A stepper on fesom-jax's pi mesh, with its default step of 30 minutes."""
  return stepper_lib.FesomStepper(
      PI_MESH, precision=precision, precipitation=precipitation
  )


@functools.cache
def _pi_mesh() -> fesom_mesh.Mesh:
  """fesom-jax's pi mesh, in double precision, as fesom-jax loads it."""
  with jax.enable_x64(True):
    return fesom_mesh.load_mesh(PI_MESH)


def _eps(precision: str) -> float:
  """One ulp near one of `precision`'s floats."""
  return float(np.finfo(_DTYPES[precision]).eps)


def _ocean(stepper: stepper_lib.FesomStepper) -> dict[str, cx.Field]:
  """`testing.ocean_inputs`' ocean, as the stepper's inputs, without a time."""
  inputs = testing.ocean_inputs(stepper)[testing.OCEAN_KEY]
  return {name: inputs[name] for name in stepper.input_coordinates}


def _air(
    stepper: stepper_lib.FesomStepper, other: bool = False
) -> dict[str, cx.Field]:
  """A record of the near-surface air, varying from node to node.

  The air is below freezing toward the poles and above it in the tropics, so
  that a total precipitation falls as both rain and snow, and the wind blows
  mostly northward, so that an unrotated or swapped component shows. Rain
  and snow given apart differ from each other and from the total.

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
      'rainfall': 1e-5 * (1.5 + np.cos(longitude)),
      'snowfall': 1e-6 * (1.0 + np.sin(latitude) ** 2),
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
        'rainfall': 0.5 * air['rainfall'],
        'snowfall': 4.0 * air['snowfall'],
    }
  return {
      name: cx.field(jnp.asarray(air[name], jnp.float32), stepper.nodes)
      for name in stepper.forcing_coordinates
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


def _fesom_jax_interval(precision: str, params=None, **physics):
  """`STEPS` of fesom-jax's steps, called directly, as its runs step.

  With no runoff, no static sea ice and no salinity restoring, the target
  being the surface salinity each step starts from. The mesh, operator and
  constants are built in double precision and, in single, rounded to float32
  with fesom-jax's single-precision preconditioner, as its own runs build
  them.

  Args:
    precision: the precision fesom-jax runs in.
    params: the values of the physics; None for fesom-jax's defaults.
    **physics: the physics, as `fesom_jax.step.step`'s arguments; none for
      the stepper's default, TKE mixing.

  Returns:
    A function of the State, the air (`SURFACE_AIR` and the precipitation in
    either form of `PRECIPITATION`, in their units) and tendency rates (the
    stepper's, in its units), giving the State after.
  """
  mesh = _pi_mesh()
  seconds = 1800.0
  with jax.enable_x64(True):
    zero = np.zeros(mesh.nod2D)
    constants = (
        mesh,
        fesom_ssh.build_ssh_operator(
            mesh, dt=seconds, precond_variant=int(precision == 'single')
        ),
        surface_forcing._static_from_mesh(mesh, zero, zero),  # pylint: disable=protected-access
        rotation.node_frame(mesh),
        rotation.element_frame(mesh),
    )
    if precision == 'single':
      constants = fesom_precision.cast_tree(constants)
  mesh, operator, static, node_frame, element_frame = constants
  physics = physics or {'tke_cfg': fesom_tke.TkeConfig()}
  if params is not None:
    physics |= {'params': params}

  def interval(ocean, air, rates):
    # the air in fesom-jax's units and frame: degrees Celsius, the wind in
    # the rotated frame, the rain and snow in m/s of water (1000 kg/m^3), a
    # total as snow where the air is below freezing and rain elsewhere, and
    # FESOM2's constant chlorophyll
    celsius = air['air_temperature'] - 273.15
    u_air, v_air = rotation.to_model_frame(
        air['u_wind'], air['v_wind'], node_frame
    )
    if 'precipitation' in air:
      water = air['precipitation'] / 1000.0
      rain = jnp.where(celsius < 0.0, 0.0, water)
      snow = jnp.where(celsius < 0.0, water, 0.0)
    else:
      rain = air['rainfall'] / 1000.0
      snow = air['snowfall'] / 1000.0
    forcing = dict(
        Tair=celsius,
        u_air=u_air,
        v_air=v_air,
        prec_rain=rain,
        prec_snow=snow,
        shum=air['specific_humidity'],
        shortwave=air['downward_shortwave'],
        longwave=air['downward_longwave'],
        chl=jnp.full_like(celsius, fesom_config.CHL_CONST),
    )
    # a kelvin and a degree Celsius are the same size, so their rates are
    # equal; the acceleration in the rotated frame
    u, v = rotation.to_model_frame(
        rates['u_velocity'], rates['v_velocity'], element_frame, axis=0
    )
    held = fesom_step.HeldTendencies(
        T=rates['temperature'], S=rates['salinity'], uv=jnp.stack([u, v], -1)
    )

    def one_step(ocean, first):
      ocean = fesom_step.step(
          ocean,
          mesh,
          operator,
          jnp.zeros((mesh.elem2D, 2), ocean.T.dtype),
          dt=seconds,
          is_first_step=first,
          step_forcing=surface_forcing.StepForcing(
              **forcing, Ssurf_month=ocean.S[:, 0]
          ),
          forcing_static=static,
          tendencies=held,
          **physics,
      )
      return ocean, None

    # only the first step is the Adams-Bashforth first step
    return jax.lax.scan(one_step, ocean, np.arange(STEPS) == 0)[0]

  return interval


def _floats(fields) -> dict[str, np.dtype]:
  """The dtype of each floating field of `fields`."""
  return {
      name: np.dtype(field.data.dtype)
      for name, field in fields.items()
      if np.issubdtype(field.data.dtype, np.floating)
  }


class FesomStepperTest(parameterized.TestCase):

  def test_its_coordinates_are_the_meshs(self):
    stepper = _pi_stepper('single')
    mesh = _pi_mesh()
    # the nodes are where they are on the Earth, in degrees: fesom-jax's
    # rotation takes their rotated positions back to the geographic
    rotated = np.asarray(mesh.coord_nod2D)
    longitude, latitude = rotation.geographic_coordinates(
        rotated[:, 0], rotated[:, 1]
    )
    np.testing.assert_allclose(
        np.deg2rad(stepper.nodes.latitude), latitude, atol=1e-9
    )
    # longitudes agree around the circle, whichever turn each is given in
    turns = np.deg2rad(stepper.nodes.longitude) - longitude
    np.testing.assert_allclose(np.sin(turns), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.cos(turns), 1.0, atol=1e-9)
    # fesom-jax pads its nl - 1 layers to nl, as many as their interfaces
    for axis, name, size in (
        (stepper.nodes, coordinates.NODES, mesh.nod2D),
        (stepper.elements, coordinates.ELEMENTS, mesh.elem2D),
        (stepper.levels, coordinates.LEVELS, mesh.nl),
        (stepper.interfaces, coordinates.INTERFACES, mesh.nl),
    ):
      with self.subTest(name):
        self.assertEqual(axis.dims, (name,))
        self.assertEqual(axis.shape, (size,))

  # Compiling its several intervals takes over a minute on CI's runners.
  @_EACH_PRECISION
  @pytest.mark.slow
  def test_keeps_the_interval_contract(self, precision):
    stepper = _pi_stepper(precision)
    testing.check_interval_contract(
        self,
        stepper,
        _ocean(stepper),
        _air(stepper),
        _air(stepper, other=True),
        _tendencies(stepper),
    )

  @_EACH_PRECISION
  def test_works_in_its_precision_whatever_jaxs_64_bit_mode(self, precision):
    if precision == 'single':
      expected = {name: np.float32 for name in stepper_lib.STATE_AXES}
      expected |= {name: np.float64 for name in _FLOAT64_IN_SINGLE}
    else:
      expected = {name: np.float64 for name in stepper_lib.STATE_AXES}
    starts = {}
    for x64 in (False, True):
      with self.subTest(f'x64_{x64}'), jax.enable_x64(x64):
        stepper = stepper_lib.FesomStepper(PI_MESH, precision=precision)
        start = stepper.cold_start(_ocean(stepper))
        stepped = jax.eval_shape(
            lambda state, air, s=stepper: s.interval(state, air, steps=1),
            start,
            _air(stepper),
        )
        for name, state in (('start', start), ('stepped', stepped)):
          dtypes = _floats(state)
          self.assertEqual(dtypes, {k: expected[k] for k in dtypes}, name)
        self.assertEqual(
            set(_floats(stepper.prognostic_values(start)).values()),
            {np.dtype(_DTYPES[precision])},
        )
        starts[x64] = start
    for name, field in starts[False].items():
      np.testing.assert_array_equal(
          field.data, starts[True][name].data, err_msg=name
      )

  @_EACH_PRECISION
  def test_a_cold_start_holds_its_inputs_in_fesom_jaxs_units_and_frame(
      self, precision
  ):
    stepper = _pi_stepper(precision)
    mesh = _pi_mesh()
    inputs = _ocean(stepper)
    ocean = stepper.as_fesom_state(stepper.cold_start(inputs))
    wet = np.asarray(mesh.node_layer_mask, bool)
    wet_elements = np.asarray(mesh.elem_layer_mask, bool)
    given = {
        name: np.asarray(field.data, np.float64)
        for name, field in inputs.items()
    }
    self.assertTrue(np.any(~wet) and np.any(~wet_elements))
    eps = _eps(precision)
    # two roundings, the constant's and the difference's, each at most half
    # an ulp of the kelvin
    np.testing.assert_allclose(
        np.asarray(ocean.T)[wet],
        (given['temperature'] - 273.15)[wet],
        rtol=0,
        atol=2 * eps * np.max(given['temperature']),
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
    speed = np.max(np.hypot(given['u_velocity'], given['v_velocity']))
    for component, expected in ((0, u), (1, v)):
      np.testing.assert_allclose(
          np.asarray(ocean.uv[..., component])[wet_elements],
          expected[wet_elements],
          rtol=0,
          atol=_ROUND_TRIP['u_velocity'] * eps * speed,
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

  @_EACH_PRECISION
  def test_shows_a_cold_start_as_its_inputs(self, precision):
    stepper = _pi_stepper(precision)
    mesh = _pi_mesh()
    inputs = _ocean(stepper)
    values = stepper.prognostic_values(stepper.cold_start(inputs))
    wet = np.asarray(mesh.node_layer_mask, bool)
    wet_elements = np.asarray(mesh.elem_layer_mask, bool)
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
      shown = np.asarray(values[name].data, np.float64)
      np.testing.assert_allclose(
          shown[mask],
          given[name][mask],
          rtol=0,
          atol=_ROUND_TRIP[name] * _eps(precision) * scale[name],
          err_msg=name,
      )
    np.testing.assert_array_equal(
        values['sea_surface_height'].data, given['sea_surface_height']
    )
    for surface, name in (
        ('sea_surface_temperature', 'temperature'),
        ('sea_surface_salinity', 'salinity'),
    ):
      np.testing.assert_array_equal(
          values[surface].data, np.asarray(values[name].data)[:, 0]
      )

  @_EACH_PRECISION
  def test_differentiates_a_cold_start_and_its_values(self, precision):
    stepper = _pi_stepper(precision)
    inputs = _ocean(stepper)

    def mean_surface_temperature(inputs):
      values = stepper.prognostic_values(stepper.cold_start(inputs))
      return jnp.mean(jnp.asarray(values['sea_surface_temperature'].data))

    gradients = jax.grad(mean_surface_temperature)(inputs)
    # the surface temperature of each wet node is its input's, and the mean
    # weighs each node by one over their number; the inputs, and so their
    # gradients, are float32, rounding that weight
    wet = np.asarray(_pi_mesh().node_layer_mask, bool)
    expected = np.zeros(wet.shape)
    expected[:, 0] = wet[:, 0] / wet.shape[0]
    np.testing.assert_allclose(
        gradients['temperature'].data,
        expected,
        rtol=_eps('single'),
        atol=0,
    )
    for name in ('salinity', 'u_velocity', 'v_velocity', 'sea_surface_height'):
      np.testing.assert_array_equal(gradients[name].data, 0.0, err_msg=name)

  @_EACH_PRECISION
  def test_steps_as_fesom_jax_steps(self, precision):
    self._assert_steps_as_fesom_jax_steps(_pi_stepper(precision))

  def test_steps_given_rain_and_snow_apart_as_fesom_jax_steps(self):
    # without sea ice fesom-jax takes only their sum, so this shows that the
    # stepper takes both, in fesom-jax's units, but not which is which
    stepper = _pi_stepper('single', precipitation='rain_and_snow')
    self.assertContainsSubset(
        {'rainfall', 'snowfall'}, stepper.forcing_coordinates
    )
    self.assertNotIn('precipitation', stepper.forcing_coordinates)
    self._assert_steps_as_fesom_jax_steps(stepper)

  def test_steps_with_other_physics_as_fesom_jax_steps(self):
    # PP mixing in place of TKE, GM/Redi, NG5's stronger viscosity, and a
    # halved GM diffusivity ceiling and doubled background diffusivity
    gm = fesom_gm.GMConfig()
    viscosity = fesom_config.ViscConfig(gamma1=0.2)
    with jax.enable_x64(True):
      params = fesom_params.Params.defaults(gm)
      params = dataclasses.replace(
          params, k_gm=0.5 * params.k_gm, k_ver=2.0 * params.k_ver
      )
      params = fesom_precision.cast_tree(params)
    stepper = stepper_lib.FesomStepper(
        PI_MESH,
        physics=stepper_lib.FesomPhysics(tke=None, gm=gm, visc=viscosity),
        params=params,
    )
    self._assert_steps_as_fesom_jax_steps(
        stepper, params=params, gm_cfg=gm, visc_cfg=viscosity
    )

  def _assert_steps_as_fesom_jax_steps(self, stepper, **reference):
    """Asserts that `stepper` steps as `_fesom_jax_interval(**reference)`."""
    precision = stepper.precision
    start = stepper.cold_start(_ocean(stepper))
    air = _air(stepper)
    tendencies = _tendencies(stepper)
    stepped = jax.jit(
        lambda state, air, held: stepper.interval(
            state, air, steps=STEPS, tendencies=held
        )
    )(start, air, tendencies)
    # one program, as the stepper's, given the values the stepper is: XLA
    # may round a step compiled alone, or one folding its inputs in as
    # constants, otherwise
    dtype = _DTYPES[precision]
    with stepper_lib.precision_scope(precision):
      expected = jax.jit(_fesom_jax_interval(precision, **reference))(
          stepper.as_fesom_state(start),
          {name: jnp.asarray(field.data, dtype) for name, field in air.items()},
          {
              name: jnp.asarray(field.data, dtype)
              for name, field in tendencies.items()
          },
      )
    stepped = stepper.as_fesom_state(stepped)
    for name in ('T', 'S', 'uv', 'eta_n', 'tke', 'Kv'):
      np.testing.assert_array_equal(
          getattr(stepped, name), getattr(expected, name), err_msg=name
      )

  def test_its_wet_areas_are_the_water_in_fesom_jaxs_cells(self):
    stepper = _pi_stepper('single')
    mesh = _pi_mesh()
    areas = stepper.wet_areas
    nodes = np.asarray(areas.nodes.data)
    elements = np.asarray(areas.elements.data)
    for name, values, wet in (
        ('nodes', nodes, mesh.node_layer_mask),
        ('elements', elements, mesh.elem_layer_mask),
    ):
      with self.subTest(name):
        wet = np.asarray(wet, bool)
        self.assertTrue(np.all(values[wet] > 0))
        np.testing.assert_array_equal(values[~wet], 0.0)
        # fesom-jax pads its layers with a level dry everywhere
        np.testing.assert_array_equal(values[:, -1], 0.0)
    # a node's control volume takes a third of each triangle around it, so
    # the surface's areas add up alike; each area is rounded to float32 once
    np.testing.assert_allclose(
        nodes[:, 0].sum(), elements[:, 0].sum(), rtol=_eps('single')
    )
    self.assertEqual(
        losses.wet_levels(areas),
        int(np.asarray(mesh.node_layer_mask, bool).any(axis=0).sum()),
    )

  def test_a_loss_on_it_scores_the_wet_cells_alone(self):
    stepper = _pi_stepper('single')
    values = stepper.prognostic_values(stepper.cold_start(_ocean(stepper)))
    target = {name: values[name] for name in ('temperature',)}
    wet = np.asarray(stepper.wet_areas.nodes.data) > 0
    temperature = np.asarray(target['temperature'].data)
    # one kelvin too warm in the water, and far off on the dry cells
    forecast = {
        'temperature': cx.field(
            np.where(wet, temperature + 1.0, 1e6).astype(np.float32),
            cx.get_coordinate(target['temperature']),
        )
    }
    loss = losses.mse_loss(
        stepper, {'temperature': 1.0}, data_key=testing.OCEAN_KEY
    )
    total = loss.evaluate_total(
        {testing.OCEAN_KEY: forecast}, {testing.OCEAN_KEY: target}
    )
    # the squared error is one wherever it counts: 300 K plus one is rounded
    # to float32 within 2^-16 K, so its square within 2^-15 of one, 256 of
    # float32's eps; as much again for the sums
    np.testing.assert_allclose(
        np.asarray(total.data), 1.0, rtol=512 * _eps('single')
    )

  def test_refuses_what_it_cannot_step(self):
    for name, build in (
        (
            'no_step',
            lambda: stepper_lib.FesomStepper(
                PI_MESH, dt=np.timedelta64(0, 's')
            ),
        ),
        (
            'a_part_second',
            lambda: stepper_lib.FesomStepper(
                PI_MESH, dt=np.timedelta64(1500, 'ms')
            ),
        ),
        (
            'a_precision_fesom_jax_lacks',
            lambda: stepper_lib.FesomStepper(PI_MESH, precision='half'),
        ),
        (
            'a_form_of_precipitation_it_lacks',
            lambda: stepper_lib.FesomStepper(PI_MESH, precipitation='hail'),
        ),
        (
            'two_vertical_mixings',
            lambda: stepper_lib.FesomPhysics(kpp=fesom_kpp.KppConfig()),
        ),
        (
            'kpp_in_single_precision',
            lambda: stepper_lib.FesomStepper(
                PI_MESH,
                physics=stepper_lib.FesomPhysics(
                    tke=None, kpp=fesom_kpp.KppConfig()
                ),
            ),
        ),
    ):
      with self.subTest(name):
        # fesom-jax refuses what it has not ported as not implemented
        with self.assertRaises((ValueError, NotImplementedError)):
          build()


class OceanModelTest(absltest.TestCase):

  def test_an_ocean_under_warmer_air_ends_warmer_at_the_surface(self):
    stepper = _pi_stepper('single')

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
