"""fesom-jax's ocean physics as an `OceanStepper`.

`FesomStepper` steps fesom-jax's `State` with `fesom_jax.step.step`. It holds
what a step needs besides the state, built once from the mesh: the mesh
itself, the free-surface operator, the static forcing constants and the
rotated frame at the nodes and elements. The physics is fesom-jax's ocean
with TKE vertical mixing and its default viscosity, in double precision,
without sea ice, GM/Redi, river runoff or salinity restoring.

The state is the arrays of fesom-jax's `State` as labelled fields, on the
axes `STATE_AXES` gives each, and the flag `FIRST_STEP`, true until the first
step after a cold start, which fesom-jax steps as its Adams-Bashforth first
step.

fesom-jax works in degrees Celsius and in the mesh's rotated frame; the
stepper's interface, as every `OceanStepper`'s, is in SI units, with
temperatures in kelvin and vectors east and north. The stepper converts at
the interface:

  inputs        temperature (K), salinity (psu) on the nodes' layers;
                u_velocity, v_velocity (m/s, east and north) on the
                elements' layers; optionally sea_surface_height (m) on the
                nodes, flat when absent
  forcing       the near-surface air on the nodes, `SURFACE_AIR`, which
                fesom-jax's bulk formulae turn into the surface fluxes
  tendencies    of the temperature (K/s), salinity (psu/s) and velocity
                (m/s^2, east and north), held over every step

Its prognostic values are the inputs, and the sea-surface temperature and
salinity. fesom-jax leaves its dry cells at zero, so the values there are
273.15 K, no salinity and no velocity.

Precision. Importing fesom-jax turns on JAX's 64-bit mode for the process
(`fesom_jax.config`). The stepper steps in double precision, so it is built,
traced and run with the mode on.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses

import coordax as cx
from fesom_jax import ale
from fesom_jax import config as fesom_config
from fesom_jax import mesh as fesom_mesh
from fesom_jax import pp
from fesom_jax import rotation
from fesom_jax import ssh as fesom_ssh
from fesom_jax import state as fesom_state
from fesom_jax import step as fesom_step
from fesom_jax import surface_forcing
from fesom_jax import tke as fesom_tke
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import stepper as stepper_lib
from neuralgcm.ocean.fesom import coordinates as fesom_coordinates
import numpy as np

CELSIUS_TO_KELVIN = 273.15
FRESH_WATER_DENSITY = 1000.0  # kg/m^3
DEFAULT_TIMESTEP = np.timedelta64(30, 'm')

# The near-surface air the stepper's forcing holds, each on the nodes.
SURFACE_AIR = {
    'air_temperature': 'K',
    'specific_humidity': 'kg/kg',
    'u_wind': 'm/s, east',
    'v_wind': 'm/s, north',
    'downward_shortwave': 'W/m^2',
    'downward_longwave': 'W/m^2',
    # rain and snow: snow where the air is below freezing
    'precipitation': 'kg/m^2/s',
}

# The state's flag, true until the first step after a cold start.
FIRST_STEP = 'first_step'

_TRACERS = {'temperature': 'T', 'salinity': 'S'}
_VELOCITY = ('u_velocity', 'v_velocity')

_NODES = (coordinates.NODES,)
_ELEMENTS = (coordinates.ELEMENTS,)
_NODE_VOLUME = (coordinates.NODES, coordinates.LEVELS)
_ELEMENT_VOLUME = (coordinates.ELEMENTS, coordinates.LEVELS)
_NODE_INTERFACES = (coordinates.NODES, coordinates.INTERFACES)
_ELEMENT_INTERFACES = (coordinates.ELEMENTS, coordinates.INTERFACES)
_UV = (coordinates.ROTATED_UV_COMPONENTS,)

# The axes of each array of fesom-jax's State that the stepper's physics sets;
# its other fields are None. Written out rather than worked out from shapes,
# so that a fesom-jax that adds or reshapes a field is refused, not labelled
# by guess. Layer values are on the levels, values between layers on the
# interfaces.
STATE_AXES: dict[str, tuple[str, ...]] = {
    # the tracers, their Adams-Bashforth history and their increment
    'T': _NODE_VOLUME,
    'S': _NODE_VOLUME,
    'T_old': _NODE_VOLUME,
    'S_old': _NODE_VOLUME,
    'del_ttf': _NODE_VOLUME,
    # the velocity, its right-hand side and Adams-Bashforth history, and both
    # averaged onto the nodes
    'uv': _ELEMENT_VOLUME + _UV,
    'uv_rhs': _ELEMENT_VOLUME + _UV,
    'uv_rhsAB': _ELEMENT_VOLUME + _UV,
    'uvnode': _NODE_VOLUME + _UV,
    'uvnode_rhs': _NODE_VOLUME + _UV,
    # the vertical velocity, its explicit and implicit parts, and its CFL
    # number
    'w': _NODE_INTERFACES,
    'w_e': _NODE_INTERFACES,
    'w_i': _NODE_INTERFACES,
    'cfl_z': _NODE_INTERFACES,
    # the free surface: its height, increment and right-hand sides
    'eta_n': _NODES,
    'd_eta': _NODES,
    'ssh_rhs': _NODES,
    'ssh_rhs_old': _NODES,
    'hbar': _NODES,
    'hbar_old': _NODES,
    # the layer thicknesses
    'hnode': _NODE_VOLUME,
    'hnode_new': _NODE_VOLUME,
    'helem': _ELEMENT_VOLUME,
    # density, pressure and its gradient
    'density': _NODE_VOLUME,
    'hpressure': _NODE_VOLUME,
    'pgf_x': _ELEMENT_VOLUME,
    'pgf_y': _ELEMENT_VOLUME,
    # the buoyancy frequency and the vertical mixing
    'bvfreq': _NODE_INTERFACES,
    'Kv': _NODE_INTERFACES,
    'Av': _ELEMENT_INTERFACES,
    'tke': _NODE_INTERFACES,
    # the sea ice, which fesom-jax holds, at rest, without its sea ice: cover,
    # ice and snow volume, velocity, skin temperature and internal stresses
    'a_ice': _NODES,
    'm_ice': _NODES,
    'm_snow': _NODES,
    'u_ice': _NODES,
    'v_ice': _NODES,
    't_skin': _NODES,
    'sigma11': _ELEMENTS,
    'sigma12': _ELEMENTS,
    'sigma22': _ELEMENTS,
}


class FesomConstant(nnx.Variable):
  """fesom-jax's static data in a stepper, such as its mesh and operator.

  A variable rather than plain data, so that a jit around the model takes it
  as an argument rather than folding it into the program as constants, and
  terrax's trainer and checkpoints can replace it whole (`nnx.update`):
  fesom-jax holds much of it in NamedTuples, whose leaves cannot be set one by
  one. Not an `nnx.Param`, so never trained.
  """


class FesomStepper(stepper_lib.OceanStepper):
  """fesom-jax's ocean physics with no state of its own (module docstring).

  Attributes:
    nodes, elements, levels, interfaces: the mesh's coordinates.
  """

  def __init__(
      self,
      mesh: fesom_mesh.Mesh,
      *,
      dt: np.timedelta64 = DEFAULT_TIMESTEP,
  ):
    """Builds the stepper; call with JAX's 64-bit mode on.

    Args:
      mesh: a fesom-jax mesh (`fesom_jax.mesh.load_mesh`).
      dt: the step, a positive whole number of seconds.

    Raises:
      RuntimeError: JAX's 64-bit mode is off.
      ValueError: `dt` is not a positive whole number of seconds.
    """
    if not jax.config.jax_enable_x64:
      raise RuntimeError(
          "FesomStepper steps in double precision: build it with JAX's 64-bit"
          ' mode on, as importing fesom_jax turns it on'
      )
    seconds = dt / np.timedelta64(1, 's')
    if not (seconds > 0 and seconds == int(seconds)):
      raise ValueError(
          f'the step must be a positive whole number of seconds, not {dt}'
      )
    self._dt = nnx.static(np.timedelta64(int(seconds), 's'))
    self.nodes = nnx.static(fesom_coordinates.nodes(mesh))
    self.elements = nnx.static(fesom_coordinates.elements(mesh))
    self.levels = nnx.static(fesom_coordinates.levels(mesh))
    self.interfaces = nnx.static(fesom_coordinates.interfaces(mesh))
    self._mesh = FesomConstant(mesh)
    self._operator = FesomConstant(
        fesom_ssh.build_ssh_operator(mesh, dt=self._seconds)
    )
    # the static forcing constants as fesom-jax builds them for its own runs
    # (`surface_forcing.build_surface_forcing`), with no river runoff and no
    # static sea-ice cover, its stand-in for sea ice in runs without it
    no_runoff = no_ice = jnp.zeros(mesh.nod2D)
    self._static_forcing = FesomConstant(
        surface_forcing._static_from_mesh(mesh, no_runoff, no_ice)  # pylint: disable=protected-access
    )
    self._node_frame = FesomConstant(
        jax.tree.map(jnp.asarray, rotation.node_frame(mesh))
    )
    self._element_frame = FesomConstant(
        jax.tree.map(jnp.asarray, rotation.element_frame(mesh))
    )

  @property
  def dt(self) -> np.timedelta64:
    return self._dt

  @property
  def _seconds(self) -> float:
    return float(self._dt / np.timedelta64(1, 's'))

  @property
  def mesh(self) -> fesom_mesh.Mesh:
    """The mesh."""
    return self._mesh.get_value()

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
    return frozenset(tuple(_TRACERS) + _VELOCITY)

  @property
  def forcing_coordinates(self) -> dict[str, cx.Coordinate]:
    return {name: self.nodes for name in SURFACE_AIR}

  @property
  def tendency_coordinates(self) -> dict[str, cx.Coordinate]:
    inputs = self.input_coordinates
    return {name: inputs[name] for name in tuple(_TRACERS) + _VELOCITY}

  def cold_start(self, inputs: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
    """fesom-jax's rest state, holding `inputs` on its wet cells.

    Every field the inputs do not set is `State.rest`'s: zero momentum and
    free-surface histories, reference layer thicknesses, zero diagnostics and
    TKE (floored by the closure's first call). With no step before, the
    tracers' history is the start itself, and the velocity averaged onto the
    nodes and its vertical velocity are those of the start, as FESOM2 starts.

    Args:
      inputs: each required input and optionally the sea-surface height.

    Returns:
      The state.
    """
    mesh = self.mesh
    values = {
        name: jnp.asarray(field.data, jnp.float64)
        for name, field in inputs.items()
    }
    wet = mesh.node_layer_mask
    temperature = jnp.where(wet, values['temperature'] - CELSIUS_TO_KELVIN, 0.0)
    salinity = jnp.where(wet, values['salinity'], 0.0)
    uv = jnp.where(
        mesh.elem_layer_mask[..., None],
        self._velocity_to_model_frame(
            values['u_velocity'], values['v_velocity']
        ),
        0.0,
    )
    start = fesom_state.State.rest(mesh)
    w = ale.compute_w(mesh, uv, start.helem)
    start = dataclasses.replace(
        start,
        T=temperature,
        S=salinity,
        T_old=temperature,
        S_old=salinity,
        uv=uv,
        uvnode=pp.compute_vel_nodes(mesh, uv),
        w=w,
        w_e=w,
    )
    if 'sea_surface_height' in values:
      eta = values['sea_surface_height']
      start = dataclasses.replace(start, eta_n=eta, hbar=eta, hbar_old=eta)
    return self._to_fields(start, jnp.asarray(True))

  def interval(
      self,
      state: Mapping[str, cx.Field],
      forcing: Mapping[str, cx.Field],
      *,
      steps: int,
      tendencies: Mapping[str, cx.Field] | None = None,
  ) -> dict[str, cx.Field]:
    """`steps` of fesom-jax's steps from `state`, under one record of air.

    Each step makes its surface fluxes from the air with fesom-jax's bulk
    formulae, at the surface it starts from. Salinity is not restored: the
    restoring target of each step is the surface salinity it starts from.

    Args:
      state: the state to step from.
      forcing: the air, `SURFACE_AIR`, held over every step.
      steps: the number of steps.
      tendencies: tendencies held over every step, some of
        `tendency_coordinates`; None for none.

    Returns:
      The state after `steps` steps.
    """
    start = self.as_fesom_state(state)
    air = self._air(forcing)
    held = self._held(tendencies or {})
    # a placeholder: under a forcing, step takes the stress its bulk formulae
    # make, so these zeros are never read
    no_stress = jnp.zeros((self.mesh.elem2D, 2))

    def one_step(carry, _):
      ocean, first = carry
      # fesom-jax restores toward the target from the surface salinity the step
      # starts from, so a target equal to it restores nothing
      record = surface_forcing.StepForcing(**air, Ssurf_month=ocean.S[:, 0])
      stepped = fesom_step.step(
          ocean,
          self.mesh,
          self._operator.get_value(),
          no_stress,
          dt=self._seconds,
          is_first_step=first,
          step_forcing=record,
          forcing_static=self._static_forcing.get_value(),
          tke_cfg=fesom_tke.TkeConfig(),
          tendencies=held,
      )
      return (stepped, jnp.zeros_like(first)), None

    first = jnp.asarray(state[FIRST_STEP].data)
    (ocean, first), _ = jax.lax.scan(one_step, (start, first), length=steps)
    return self._to_fields(ocean, first)

  def prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    ocean = self.as_fesom_state(state)
    node_volume = self.input_coordinates['temperature']
    element_volume = self.input_coordinates['u_velocity']
    east, north = rotation.to_geographic(
        ocean.uv[..., 0],
        ocean.uv[..., 1],
        self._element_frame.get_value(),
        axis=0,
    )
    temperature = ocean.T + CELSIUS_TO_KELVIN
    return {
        'temperature': cx.field(temperature, node_volume),
        'salinity': cx.field(ocean.S, node_volume),
        'u_velocity': cx.field(east, element_volume),
        'v_velocity': cx.field(north, element_volume),
        'sea_surface_height': cx.field(ocean.eta_n, self.nodes),
        'sea_surface_temperature': cx.field(temperature[:, 0], self.nodes),
        'sea_surface_salinity': cx.field(ocean.S[:, 0], self.nodes),
    }

  def as_fesom_state(self, state: Mapping[str, cx.Field]) -> fesom_state.State:
    """`state`'s arrays, without their labels, as fesom-jax's State.

    The fields of the State that `state` does not hold are None.
    """
    return fesom_state.State(**{
        name: jnp.asarray(field.data)
        for name, field in state.items()
        if name != FIRST_STEP
    })

  def _to_fields(
      self, ocean: fesom_state.State, first: jax.Array
  ) -> dict[str, cx.Field]:
    """`ocean`'s arrays on their `STATE_AXES`, and the first-step flag.

    Raises:
      ValueError: `ocean` holds an array that `STATE_AXES` gives no axes.
    """
    axes = {
        axis.dims[0]: axis
        for axis in (
            self.nodes,
            self.elements,
            self.levels,
            self.interfaces,
            coordinates.rotated_uv_components(),
        )
    }
    fields = {}
    for field in dataclasses.fields(ocean):
      values = getattr(ocean, field.name)
      if values is None:
        continue
      if field.name not in STATE_AXES:
        raise ValueError(
            f'State.{field.name} holds an array, but STATE_AXES gives it no'
            ' axes'
        )
      fields[field.name] = cx.field(
          values, *(axes[name] for name in STATE_AXES[field.name])
      )
    return fields | {FIRST_STEP: cx.field(first)}

  def _velocity_to_model_frame(
      self, east: jax.Array, north: jax.Array
  ) -> jax.Array:
    """East and north [elem2D, nl] as fesom-jax's `uv` [elem2D, nl, 2]."""
    u, v = rotation.to_model_frame(
        east, north, self._element_frame.get_value(), axis=0
    )
    return jnp.stack([u, v], axis=-1)

  def _air(self, forcing: Mapping[str, cx.Field]) -> dict[str, jax.Array]:
    """The air as the fields of fesom-jax's record but its restoring target.

    fesom-jax takes the air temperature in degrees Celsius, the wind in the
    rotated frame and the rain and snow apart, in m/s of water; the
    precipitation falls as snow where the air is below freezing. The
    chlorophyll that sets how deep the shortwave reaches is FESOM2's constant
    (`fesom_jax.config.CHL_CONST`).
    """
    air = {
        name: jnp.asarray(forcing[name].data, jnp.float64)
        for name in SURFACE_AIR
    }
    celsius = air['air_temperature'] - CELSIUS_TO_KELVIN
    u, v = rotation.to_model_frame(
        air['u_wind'], air['v_wind'], self._node_frame.get_value()
    )
    water = air['precipitation'] / FRESH_WATER_DENSITY
    freezing = celsius < 0.0
    return dict(
        u_air=u,
        v_air=v,
        shum=air['specific_humidity'],
        shortwave=air['downward_shortwave'],
        longwave=air['downward_longwave'],
        Tair=celsius,
        prec_rain=jnp.where(freezing, 0.0, water),
        prec_snow=jnp.where(freezing, water, 0.0),
        chl=jnp.full_like(celsius, fesom_config.CHL_CONST),
    )

  def _held(
      self, tendencies: Mapping[str, cx.Field]
  ) -> fesom_step.HeldTendencies:
    """`tendencies` as fesom-jax's, the velocity's in the rotated frame."""
    rates = {
        name: jnp.asarray(field.data, jnp.float64)
        for name, field in tendencies.items()
    }
    held = {key: rates[name] for name, key in _TRACERS.items() if name in rates}
    if any(name in rates for name in _VELOCITY):
      zero = jnp.zeros(self.input_coordinates['u_velocity'].shape)
      held['uv'] = self._velocity_to_model_frame(
          rates.get('u_velocity', zero), rates.get('v_velocity', zero)
      )
    return fesom_step.HeldTendencies(**held)
