"""fesom-jax's ocean physics as an `OceanStepper`.

`FesomStepper` steps fesom-jax's `State` with `fesom_jax.step.step`. It holds
what a step needs besides the state, built once from the mesh it loads: the
mesh itself, the free-surface operator, the static forcing constants and the
rotated frame at the nodes and elements. The physics is configured by a
`FesomPhysics`, fesom-jax's own configurations of it, and fesom-jax's tunable
`Params`; by default TKE vertical mixing and fesom-jax's default viscosity and
values, without GM/Redi. The stepper does not run sea ice, the zstar vertical
coordinate, river runoff or salinity restoring.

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
                elements' layers; sea_surface_height (m) on the nodes
  forcing       the near-surface air on the nodes, `SURFACE_AIR`, and the
                precipitation in the form the stepper takes
                (`PRECIPITATION`), which fesom-jax's bulk formulae turn into
                the surface fluxes
  tendencies    of the temperature (K/s), salinity (psu/s) and velocity
                (m/s^2, east and north), held over every step

Its prognostic values are the inputs, and the sea-surface temperature and
salinity. fesom-jax leaves its dry cells at zero, so the values there are
273.15 K, no salinity and no velocity.

Precision. The stepper works in the precision it is built with, whatever
JAX's 64-bit mode outside it, as FESOM2 builds: "single", float32 but for
what FESOM2 keeps in float64 (`fesom_jax.precision`), or "double". It loads
the mesh and builds its constants in double precision, as fesom-jax builds
its own, and rounds them to its precision. On a GPU, a single-precision
program keeps FESOM2's roundings only when compiled with fesom-jax's
`precision.compiler_options('single')`, which the jit that holds the stepper
must pass; XLA on a CPU keeps them without.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import functools
import pathlib
from typing import Any

import coordax as cx
from fesom_jax import ale
from fesom_jax import config as fesom_config
from fesom_jax import gm as fesom_gm
from fesom_jax import mesh as fesom_mesh
from fesom_jax import params as fesom_params
from fesom_jax import precision as fesom_precision
from fesom_jax import rotation
from fesom_jax import run_config as fesom_run_config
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
import numpy as np

PRECISIONS = fesom_precision.PRECISIONS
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
}

# The precipitation the forcing also holds, on the nodes, in each form a
# stepper can take it: "total", rain and snow together, which the stepper
# takes as snow where the air is below freezing and rain elsewhere; or
# "rain_and_snow", each given apart, as a dataset that splits them gives them.
PRECIPITATION = {
    'total': {'precipitation': 'kg/m^2/s'},
    'rain_and_snow': {'rainfall': 'kg/m^2/s', 'snowfall': 'kg/m^2/s'},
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
    # in single precision only, what each step's tracers lose to rounding,
    # carried into the next
    'carry_T': _NODE_VOLUME,
    'carry_S': _NODE_VOLUME,
}

# The fields of the State a cold start takes as `State.rest` has them: zero
# right-hand sides, histories, diagnostics and sea ice; the reference layer
# thicknesses; the TKE, which the closure floors on its first call; and the
# velocity on the nodes, which a step under a forcing first remakes from `uv`.
_AT_REST = (
    'del_ttf',
    'uv_rhs',
    'uv_rhsAB',
    'uvnode',
    'uvnode_rhs',
    'w_i',
    'cfl_z',
    'd_eta',
    'ssh_rhs',
    'ssh_rhs_old',
    'hnode',
    'hnode_new',
    'helem',
    'density',
    'hpressure',
    'pgf_x',
    'pgf_y',
    'bvfreq',
    'Kv',
    'Av',
    'tke',
    'a_ice',
    'm_ice',
    'm_snow',
    'u_ice',
    'v_ice',
    't_skin',
    'sigma11',
    'sigma12',
    'sigma22',
)


def precision_scope(precision: str):
  """A context in which JAX works in `precision`, one of `PRECISIONS`.

  "double" turns JAX's 64-bit mode on; "single" is fesom-jax's
  `precision.scope`, in which float32 is the default and float64 is made only
  where asked for, as FESOM2 keeps it.
  """
  if fesom_precision.check(precision) == 'single':
    return fesom_precision.scope('single')
  return jax.enable_x64(True)


def _differentiable_in(precision: str, fn: Callable[..., Any], *args) -> Any:
  """`fn(*args)`, traced and differentiated in `precision_scope(precision)`.

  JAX traces a function's derivative where the derivative is taken, so a
  scope entered inside `fn` would leave its backward pass to JAX's mode
  outside, which truncates float64 to float32. As fesom-jax's own adjoint
  (`fesom_jax.adjoint`), the backward pass is traced in the scope too.

  Args:
    precision: one of `PRECISIONS`.
    fn: a function of pytrees of arrays.
    *args: its arguments.

  Returns:
    `fn(*args)`.
  """

  @jax.custom_vjp
  def scoped(*args):
    with precision_scope(precision):
      return fn(*args)

  def forward(*args):
    with precision_scope(precision):
      return jax.vjp(fn, *args)

  def backward(vjp, cotangent):
    with precision_scope(precision):
      return vjp(cotangent)

  scoped.defvjp(forward, backward)
  return scoped(*args)


@dataclasses.dataclass(frozen=True)
class FesomPhysics:
  """The physics a `FesomStepper` steps with, as fesom-jax configures it.

  Each field is one of fesom-jax's own configurations, which the stepper
  passes to `fesom_jax.step.step` as it is; None turns that physics off. The
  default is TKE vertical mixing and fesom-jax's default viscosity and tracer
  advection, without GM/Redi. fesom-jax checks the combination
  (`fesom_jax.run_config.RunConfig.validate`).

  The values these physics take, such as the background diffusivity, are
  fesom-jax's `Params`, which the stepper takes apart, since they are arrays
  that may be learned rather than choices. fesom-jax's other physics are not
  fields because the stepper does not run them yet: KPP vertical mixing, which
  fesom-jax has only in double precision, not the single precision the
  stepper trains in; sea ice, which needs its own state and forcing; the zstar
  vertical coordinate, whose layer thicknesses a cold start would have to set;
  and river runoff, salinity restoring, biogeochemistry and ice-shelf
  cavities.

  Attributes:
    tke: TKE vertical mixing; None for fesom-jax's PP mixing.
    gm: GM/Redi eddy parameterization; None for none.
    visc: the horizontal viscosity.
    tracer: the tracer advection scheme.
  """

  tke: fesom_tke.TkeConfig | None = fesom_tke.TkeConfig()
  gm: fesom_gm.GMConfig | None = None
  visc: fesom_config.ViscConfig = fesom_config.ViscConfig()
  tracer: fesom_config.TracerConfig = fesom_config.TracerConfig()

  def __post_init__(self):
    # the checks of any precision; the stepper checks its own
    self.run_config('double').validate()

  def run_config(self, precision: str) -> fesom_run_config.RunConfig:
    """This physics as fesom-jax's run configuration, in `precision`.

    The stepper runs fesom-jax's forced path on the air it is given, not on
    forcing that fesom-jax reads from files, hence a forcing with no keys.

    Args:
      precision: one of `PRECISIONS`.
    """
    return fesom_run_config.RunConfig(
        tke=self.tke,
        gm=self.gm,
        visc=self.visc,
        tracer=self.tracer,
        precision=precision,
        forcing={},
    )


class FesomConstant(nnx.Variable):
  """fesom-jax's data in a stepper, such as its mesh, operator and `Params`.

  A variable rather than plain data, so that a jit around the model takes it
  as an argument rather than folding it into the program as constants, which
  would lengthen the compilation with the mesh's size. Not an `nnx.Param`, so
  never trained, nor saved in the fork's training checkpoints (the
  parameters, their optimizer's state and the normalization statistics): the
  stepper builds it again from the mesh on disk its configuration names.
  """


class FesomStepper(stepper_lib.OceanStepper):
  """fesom-jax's ocean physics with no state of its own (module docstring).

  Its methods each work in its precision, whatever JAX's 64-bit mode outside
  them, and return the state in it: in single precision float32, but for the
  layer thicknesses (`hnode`, `hnode_new`), float64 as FESOM2 keeps them.

  Attributes:
    nodes, elements, levels, interfaces: the mesh's coordinates.
  """

  def __init__(
      self,
      mesh_dir: str | pathlib.Path,
      *,
      dt: np.timedelta64 = DEFAULT_TIMESTEP,
      precision: str = 'single',
      precipitation: str = 'total',
      physics: FesomPhysics = FesomPhysics(),
      params: fesom_params.Params | None = None,
  ):
    """Builds the stepper on the mesh in `mesh_dir`.

    Args:
      mesh_dir: the directory of a fesom-jax mesh (`fesom_jax.mesh.load_mesh`),
        such as `fesom_jax.mesh.DEFAULT_PI_MESH_DIR`.
      dt: the step, a positive whole number of seconds.
      precision: the precision the stepper works in, one of `PRECISIONS`.
      precipitation: the form its forcing gives the precipitation in, one of
        `PRECIPITATION`.
      physics: the physics it steps with.
      params: fesom-jax's values of the physics; None for its defaults
        (`Params.defaults`, with `physics.gm`'s GM/Redi ceilings).

    Raises:
      ValueError: `dt` is not a positive whole number of seconds, `precision`
        is not one of `PRECISIONS`, or `precipitation` not one of
        `PRECIPITATION`.
      NotImplementedError: fesom-jax has no `physics` in `precision`.
    """
    fesom_precision.check(precision)
    physics.run_config(precision).validate()
    self._physics = nnx.static(physics)
    if precipitation not in PRECIPITATION:
      raise ValueError(
          f'precipitation must be one of {sorted(PRECIPITATION)}, not'
          f' {precipitation!r}'
      )
    self._precipitation = nnx.static(precipitation)
    seconds = dt / np.timedelta64(1, 's')
    if not (seconds > 0 and seconds == int(seconds)):
      raise ValueError(
          f'the step must be a positive whole number of seconds, not {dt}'
      )
    self._dt = nnx.static(np.timedelta64(int(seconds), 's'))
    self._precision = nnx.static(precision)
    with jax.enable_x64(True):
      mesh = fesom_mesh.load_mesh(mesh_dir)
      # the nodes where they are on the Earth: fesom-jax holds their positions
      # both geographic and in its rotated frame, in radians
      longitude, latitude = np.degrees(np.asarray(mesh.geo_coord_nod2D)).T
      self.nodes = nnx.static(coordinates.MeshNodes(longitude, latitude))
      self.elements = nnx.static(coordinates.elements(mesh.elem2D))
      # fesom-jax pads its nl - 1 layers to nl, as long as their interfaces
      self.levels = nnx.static(coordinates.levels(mesh.nl))
      self.interfaces = nnx.static(coordinates.interfaces(mesh.nl))
      # FESOM2's single-precision build takes the free surface's other
      # preconditioner (fesom_jax.run)
      operator = fesom_ssh.build_ssh_operator(
          mesh,
          dt=self._seconds,
          precond_variant=1 if precision == 'single' else 0,
      )
      # the static forcing constants as fesom-jax builds them for its own runs
      # (`surface_forcing.build_surface_forcing`), with no river runoff and no
      # static sea-ice cover, its stand-in for sea ice in runs without it
      no_runoff = no_ice = jnp.zeros(mesh.nod2D)
      static_forcing = surface_forcing._static_from_mesh(mesh, no_runoff, no_ice)  # pylint: disable=protected-access
      node_frame = jax.tree.map(jnp.asarray, rotation.node_frame(mesh))
      element_frame = jax.tree.map(jnp.asarray, rotation.element_frame(mesh))
      if params is None:
        params = fesom_params.Params.defaults(physics.gm)
      constants = (
          mesh,
          operator,
          static_forcing,
          node_frame,
          element_frame,
          params,
      )
      if precision == 'single':
        constants = fesom_precision.cast_tree(constants)
    mesh, operator, static_forcing, node_frame, element_frame, params = (
        constants
    )
    self._params = FesomConstant(params)
    self._mesh = FesomConstant(mesh)
    self._operator = FesomConstant(operator)
    self._static_forcing = FesomConstant(static_forcing)
    self._node_frame = FesomConstant(node_frame)
    self._element_frame = FesomConstant(element_frame)

  @property
  def dt(self) -> np.timedelta64:
    return self._dt

  @property
  def _seconds(self) -> float:
    return float(self._dt / np.timedelta64(1, 's'))

  @property
  def precision(self) -> str:
    """The precision the stepper works in, one of `PRECISIONS`."""
    return self._precision

  @property
  def physics(self) -> FesomPhysics:
    """The physics the stepper steps with."""
    return self._physics

  @property
  def mesh(self) -> fesom_mesh.Mesh:
    """The mesh, in the stepper's precision."""
    return self._mesh.get_value()

  @property
  def _dtype(self) -> jnp.dtype:
    """The dtype of the stepper's precision, FESOM2's working precision."""
    return jnp.float32 if self._precision == 'single' else jnp.float64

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
    return frozenset(self.input_coordinates)

  @property
  def forcing_coordinates(self) -> dict[str, cx.Coordinate]:
    names = SURFACE_AIR | PRECIPITATION[self._precipitation]
    return {name: self.nodes for name in names}

  @property
  def tendency_coordinates(self) -> dict[str, cx.Coordinate]:
    inputs = self.input_coordinates
    return {name: inputs[name] for name in tuple(_TRACERS) + _VELOCITY}

  @property
  def cell_areas(self) -> dict[str, cx.Field]:
    """fesom-jax's areas of the cells of each column.

    A node column's cells take the area of its control volume on each level
    (`areasvol`), which shrinks where the sea floor cuts into it and is zero
    below it; an element column's take its triangle's (`elem_area`) on every
    level.
    """
    mesh = self.mesh
    coordinates_of = self.input_coordinates
    elements = np.broadcast_to(
        np.asarray(mesh.elem_area)[:, None], coordinates_of['u_velocity'].shape
    )
    return {
        coordinates.NODES: cx.field(
            np.asarray(mesh.areasvol), coordinates_of['temperature']
        ),
        coordinates.ELEMENTS: cx.field(elements, coordinates_of['u_velocity']),
    }

  @property
  def ocean_mask(self) -> dict[str, cx.Field]:
    """fesom-jax's masks of the cells that hold ocean.

    Its padded last level holds none.
    """
    mesh = self.mesh
    coordinates_of = self.input_coordinates
    return {
        coordinates.NODES: cx.field(
            np.asarray(mesh.node_layer_mask, bool),
            coordinates_of['temperature'],
        ),
        coordinates.ELEMENTS: cx.field(
            np.asarray(mesh.elem_layer_mask, bool), coordinates_of['u_velocity']
        ),
    }

  def cold_start(self, inputs: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
    """fesom-jax's state at rest but for `inputs`, on its wet cells.

    The fields of the State `_AT_REST` names are `State.rest`'s; every other
    is set here, so that a field left out fails to build. With no step
    before, the tracers' history is the start itself, the vertical velocity
    is the one the start's velocity makes, and the free surface's height
    averaged over the last step is the start's.

    Args:
      inputs: each of the inputs.

    Returns:
      The state.

    Raises:
      KeyError: an input is missing.
    """
    return _differentiable_in(
        self._precision,
        self._cold_start,
        {name: inputs[name] for name in self.required_inputs},
    )

  def _cold_start(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    """`cold_start`, in the stepper's precision."""
    mesh = self.mesh
    values = {
        name: jnp.asarray(inputs[name].data, self._dtype)
        for name in self.required_inputs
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
    height = values['sea_surface_height']
    rest = fesom_state.State.rest(mesh)
    w = ale.compute_w(mesh, uv, rest.helem)
    start = fesom_state.State(
        **{name: getattr(rest, name) for name in _AT_REST},
        T=temperature,
        S=salinity,
        T_old=temperature,
        S_old=salinity,
        uv=uv,
        w=w,
        w_e=w,
        eta_n=height,
        hbar=height,
        hbar_old=height,
    )
    if self._precision == 'single':
      # float32 but for what FESOM2 keeps in float64, with no rounding
      # carried yet
      start = fesom_precision.cast_state(start)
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
      forcing: the air, each of `forcing_coordinates`, held over every step.
      steps: the number of steps.
      tendencies: tendencies held over every step, some of
        `tendency_coordinates`; None for none.

    Returns:
      The state after `steps` steps.
    """
    ocean = dict(state)
    # the flag goes in as an array, not a field: under a jit, a custom_vjp
    # passes a constant scalar such as a cold start's flag to its forward
    # pass as a Python bool, which a coordax field cannot hold
    first = jnp.asarray(ocean.pop(FIRST_STEP).data)
    # the values of the physics are an argument rather than closed over, since
    # a custom_vjp gives no gradient with respect to what it closes over;
    # nothing takes a gradient with respect to them until they are learned
    return _differentiable_in(
        self._precision,
        functools.partial(self._interval, steps=steps),
        ocean,
        first,
        dict(forcing),
        dict(tendencies or {}),
        self._params.get_value(),
    )

  def _interval(
      self,
      state: Mapping[str, cx.Field],
      first: jax.typing.ArrayLike,
      forcing: Mapping[str, cx.Field],
      tendencies: Mapping[str, cx.Field],
      params: fesom_params.Params,
      *,
      steps: int,
  ) -> dict[str, cx.Field]:
    """`interval`, in the stepper's precision, with `params`.

    Args:
      state: the state but for its first-step flag.
      first: that flag.
      forcing: as `interval`'s.
      tendencies: as `interval`'s.
      params: the values of the physics.
      steps: as `interval`'s.
    """
    start = self.as_fesom_state(state)
    air = self._air(forcing)
    held = self._held(tendencies)
    # a placeholder: under a forcing, step takes the stress its bulk formulae
    # make, so these zeros are never read
    no_stress = jnp.zeros((self.mesh.elem2D, 2), self._dtype)
    physics = self._physics.run_config(self._precision).physics_kwargs()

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
          params,
          dt=self._seconds,
          is_first_step=first,
          step_forcing=record,
          forcing_static=self._static_forcing.get_value(),
          tendencies=held,
          **physics,
      )
      return (stepped, jnp.zeros_like(first)), None

    (ocean, first), _ = jax.lax.scan(
        one_step, (start, jnp.asarray(first)), length=steps
    )
    return self._to_fields(ocean, first)

  def prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    return _differentiable_in(
        self._precision, self._prognostic_values, dict(state)
    )

  def _prognostic_values(
      self, state: Mapping[str, cx.Field]
  ) -> dict[str, cx.Field]:
    """`prognostic_values`, in the stepper's precision."""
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
    with precision_scope(self._precision):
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
    """`forcing` converted to the fields of fesom-jax's `StepForcing`.

    All but `Ssurf_month`, the salinity restoring target, which `interval`
    sets at each step. fesom-jax takes the air temperature in degrees
    Celsius, the wind in the rotated frame and the rain and snow apart, in
    m/s of water. A total precipitation falls as snow where the air is below
    freezing. Without sea ice, fesom-jax only adds rain and snow into the
    fresh-water flux, so how they are split shows only once the ocean has sea
    ice to take snow onto. The chlorophyll that sets how deep the shortwave
    reaches is FESOM2's constant (`fesom_jax.config.CHL_CONST`).
    """
    air = {
        name: jnp.asarray(forcing[name].data, self._dtype)
        for name in self.forcing_coordinates
    }
    celsius = air['air_temperature'] - CELSIUS_TO_KELVIN
    u, v = rotation.to_model_frame(
        air['u_wind'], air['v_wind'], self._node_frame.get_value()
    )
    if self._precipitation == 'rain_and_snow':
      rain = air['rainfall'] / FRESH_WATER_DENSITY
      snow = air['snowfall'] / FRESH_WATER_DENSITY
    else:
      water = air['precipitation'] / FRESH_WATER_DENSITY
      freezing = celsius < 0.0
      rain = jnp.where(freezing, 0.0, water)
      snow = jnp.where(freezing, water, 0.0)
    return dict(
        u_air=u,
        v_air=v,
        shum=air['specific_humidity'],
        shortwave=air['downward_shortwave'],
        longwave=air['downward_longwave'],
        Tair=celsius,
        prec_rain=rain,
        prec_snow=snow,
        chl=jnp.full_like(celsius, fesom_config.CHL_CONST),
    )

  def _held(
      self, tendencies: Mapping[str, cx.Field]
  ) -> fesom_step.HeldTendencies:
    """`tendencies` as fesom-jax's, the velocity's in the rotated frame."""
    rates = {
        name: jnp.asarray(field.data, self._dtype)
        for name, field in tendencies.items()
    }
    held = {key: rates[name] for name, key in _TRACERS.items() if name in rates}
    if any(name in rates for name in _VELOCITY):
      zero = jnp.zeros(self.input_coordinates['u_velocity'].shape, self._dtype)
      held['uv'] = self._velocity_to_model_frame(
          rates.get('u_velocity', zero), rates.get('v_velocity', zero)
      )
    return fesom_step.HeldTendencies(**held)
