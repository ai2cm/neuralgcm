"""Hybrid atmosphere model with explicit state."""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
import dataclasses
from typing import Literal, final, get_args

import coordax as cx
from flax import nnx
import jax
from neuralgcm.base import defaults
from neuralgcm.base import operator_utils
from neuralgcm.base import time_utils
from neuralgcm.base import units_utils
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import physics_step as physics_step_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.core import diagnostics
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units
import xarray

State = dict[str, cx.Field]
Forcings = nnx_adapter.Forcings
NONDIM_PREFIX = 'nondim_'
DIAGNOSTICS_KEY = 'diagnostics'

# Granularity of rematerialization in `Model.step`: nothing, every physics
# step, every aggregation interval, or the whole model timestep.
Remat = Literal['none', 'physics_step', 'aggregation', 'timestep']


# eq=False keeps identity hashing: nnx hashes static attributes, and hashing by
# value would fail on the `units_mapping` dict.
@dataclasses.dataclass(frozen=True, eq=False)
class ModelUnits:
  """Simulation units and the physical units of variables at the boundary.

  Datasets and queries with keys prefixed by `'nondim_'` are in simulation
  units; all others are in the physical units given by `units_mapping`.
  """

  sim_units: units.SimUnits
  units_mapping: Mapping[str, str]

  @classmethod
  def create(
      cls, sim_units: units.SimUnits, tracer_names: tuple[str, ...]
  ) -> ModelUnits:
    """Returns default physical units, with dimensionless tracers."""
    mapping = (
        dict(defaults.DEFAULT_UNITS_MAPPING)
        | {k: 'dimensionless' for k in tracer_names}
        | {f'{k}_ylm': 'dimensionless' for k in tracer_names}
    )
    return cls(sim_units, mapping)

  def nondimensionalize(self, fields: State) -> State:
    return transforms.Nondimensionalize(
        self.sim_units, inputs_to_units_mapping=dict(self.units_mapping)
    )(fields)

  def nondim_query(self, query: typing.Query) -> typing.Query:
    return units_utils.nondim_query(query, self.sim_units, self.units_mapping)

  def redimensionalize(self, fields: State) -> State:
    return units_utils.units_passage(
        fields, self.sim_units, None, self.units_mapping
    )


class Initializer(nnx.Module, abc.ABC):
  """Computes initial nondimensional prognostics from input datasets."""

  @abc.abstractmethod
  def __call__(self, inputs: dict[str, State]) -> State:
    """Returns nondimensional prognostics, including `time`."""


@final
class PrognosticsInitializer(Initializer):
  """Reads prognostics directly from a dataset of model state.

  The dataset `data_key` holds prognostics in physical units and
  `'nondim_' + data_key` holds them in simulation units; exactly one of them
  must be given. Fields are taken at zero timedelta.
  """

  def __init__(
      self,
      *,
      data_key: str,
      template: Mapping[str, cx.Coordinate],
      units: ModelUnits,
      mesh: parallelism.Mesh,
  ):
    """Initializes the initializer.

    Args:
      data_key: Key of the dataset in physical units.
      template: Coordinates of every prognostic other than `time`.
      units: Units of the model.
      mesh: Mesh constraining the sharding of the prognostics.
    """
    self.data_key = data_key
    self.template = dict(template)
    self.units = units
    self.mesh = mesh

  def __call__(self, inputs: dict[str, State]) -> State:
    nondim_key = NONDIM_PREFIX + self.data_key
    keys = [k for k in (self.data_key, nondim_key) if k in inputs]
    if len(keys) != 1:
      raise ValueError(
          f'Expected exactly one of {[self.data_key, nondim_key]} in inputs,'
          f' got {list(inputs)}.'
      )
    [key] = keys
    dataset = inputs[key]
    names = [*self.template, 'time']
    if missing := [k for k in names if k not in dataset]:
      raise ValueError(
          f'Prognostic variables {missing} not found in {key!r} with'
          f' variables {list(dataset)}.'
      )
    prognostics = {
        k: time_utils.select_zero_timedelta(dataset[k]) for k in names
    }
    time = prognostics.pop('time')
    if key == self.data_key:
      prognostics = self.units.nondimensionalize(prognostics)
    physics_step_lib.check_coordinates(
        prognostics, self.template, 'Prognostic variable'
    )
    prognostics = self.mesh.with_sharding_constraint(prognostics, 'vertical')
    return prognostics | {'time': time}


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ModelContext:
  """Auxiliary state of a `Model`, opaque outside of it."""

  physics_step: physics_step_lib.PhysicsStepContext
  operators: dict[str, nnx_adapter.NnxContext]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ModelState:
  """Complete state of a `Model`.

  Attributes:
    prognostics: Nondimensional prognostic fields, including `time`.
    context: Auxiliary state, such as random process samples and diagnostic
      accumulators, to be passed back to the model unchanged.
  """

  prognostics: State
  context: ModelContext


StepFn = Callable[['Model', ModelState], ModelState]


def _repeat(fn: StepFn, n: int) -> StepFn:
  """Returns `fn` applied `n` times, broadcasting the (unmutated) model."""
  if n == 1:
    return fn
  return nnx.scan(fn, length=n, in_axes=(None, nnx.Carry), out_axes=nnx.Carry)


def _validate_remat(remat: str):
  if remat not in get_args(Remat):
    raise ValueError(f'remat must be one of {get_args(Remat)}, got {remat!r}.')


def _maybe_remat(fn: StepFn, remat: bool) -> StepFn:
  return nnx.remat(fn) if remat else fn


@final
class Model(nnx.Module):
  """Hybrid atmosphere model advancing an explicit `ModelState`.

  Usage::

    state = model.initial_state(inputs, rng)
    state = model.step(state, forcings)
    observations = model.observe(state, queries, forcings)

  Forcings are datasets of dynamic inputs, keyed like model inputs, passed to
  every dynamic input module of the wrapped components.
  """

  def __init__(
      self,
      *,
      initializer: Initializer,
      physics_step: physics_step_lib.PhysicsStep,
      operators: Mapping[str, nnx_adapter.NnxAdapter],
      timesteps: timesteps_lib.ModelTimesteps,
      units: ModelUnits,
      mesh: parallelism.Mesh,
      remat: Remat = 'none',
  ):
    """Initializes the model.

    Args:
      initializer: Computes initial prognostics from inputs.
      physics_step: Advances prognostics by one physics timestep.
      operators: Observation operators evaluated on nondimensional
        prognostics, keyed by dataset name.
      timesteps: Model timesteps.
      units: Units of the model.
      mesh: Mesh constraining the sharding of prognostics passed to
        operators. Other arrays are sharded by the meshes of the components
        that compute them, such as the grids' spherical harmonic transforms.
      remat: Granularity of rematerialization in `step`.
    """
    _validate_remat(remat)
    reserved = [
        k
        for k in operators
        if k.startswith(NONDIM_PREFIX) or k == DIAGNOSTICS_KEY
    ]
    if reserved:
      raise ValueError(
          f'Operator keys must not start with {NONDIM_PREFIX!r} or be'
          f' {DIAGNOSTICS_KEY!r}, got {reserved}.'
      )
    nnx_adapter.check_no_shared_state(
        [*physics_step.adapters(), *operators.values()]
    )
    self.initializer = initializer
    self.physics_step = physics_step
    self.operators = nnx.data(dict(operators))
    self.timesteps = timesteps
    self.units = units
    self.mesh = mesh
    self.remat = remat

  @property
  def timestep(self) -> np.timedelta64:
    return self.timesteps.timestep

  def initial_state(
      self, inputs: dict[str, State], rng: cx.Field
  ) -> ModelState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the initializer.
      rng: Key for random processes. It is split into a key for the physics
        step and a key for the operators, which is split again across
        operators in order.

    Returns:
      The initial state.
    """
    split_two = lambda k: tuple(jax.random.split(k, 2))
    physics_rng, operators_rng = cx.cmap(split_two)(rng)
    split_operators = lambda k: tuple(jax.random.split(k, len(self.operators)))
    operator_rngs = cx.cmap(split_operators)(operators_rng)
    context = ModelContext(
        physics_step=self.physics_step.init_context(physics_rng),
        operators={
            k: op.init_context(key)
            for (k, op), key in zip(self.operators.items(), operator_rngs)
        },
    )
    return ModelState(self.initializer(inputs), context)

  def _physics_step(self, state: ModelState, forcings: Forcings) -> ModelState:
    prognostics, physics_context = self.physics_step(
        state.prognostics, state.context.physics_step, forcings
    )
    operators = {
        k: op.advance(state.context.operators[k])
        for k, op in self.operators.items()
    }
    return ModelState(prognostics, ModelContext(physics_context, operators))

  def step(self, state: ModelState, forcings: Forcings) -> ModelState:
    """Returns `state` advanced by one model timestep.

    Random processes of operators advance with every physics step, like those
    of the physics step.

    Args:
      state: State to advance.
      forcings: Dynamic inputs covering the timestep.

    Returns:
      The advanced state.
    """

    # The model is passed through nnx transforms rather than closed over,
    # because nnx transforms inside it refuse modules from outer traces.
    def physics_step(model: Model, state: ModelState) -> ModelState:
      return model._physics_step(state, forcings)  # pylint: disable=protected-access

    physics_step = _maybe_remat(physics_step, self.remat == 'physics_step')
    aggregate = _maybe_remat(
        _repeat(physics_step, self.timesteps.num_physics_steps),
        self.remat == 'aggregation',
    )
    timestep = _maybe_remat(
        _repeat(aggregate, self.timesteps.num_aggregation_steps),
        self.remat == 'timestep',
    )
    return timestep(self, state)

  def _observe_nondim(
      self,
      state: ModelState,
      queries: typing.Queries,
      forcings: Forcings,
  ) -> typing.Observation:
    prognostics = self.mesh.with_sharding_constraint(
        state.prognostics, 'vertical'
    )
    outputs = {}
    for k, query in queries.items():
      if k in self.operators:
        outputs[k], _ = self.operators[k].apply(
            state.context.operators[k],
            forcings,
            lambda m, q=query: m.observe(prognostics, q),
        )
      elif k == DIAGNOSTICS_KEY:
        values = self.physics_step.diagnostic_values(state.context.physics_step)
        operator = observation_operators.DataObservationOperator(values)
        outputs[k] = operator.observe({}, query)
      else:
        raise ValueError(
            f'No observation operator for key {k!r}, available:'
            f' {sorted([*self.operators, DIAGNOSTICS_KEY])}.'
        )
    return outputs

  def observe(
      self,
      state: ModelState,
      queries: typing.Queries,
      forcings: Forcings,
  ) -> typing.Observation:
    """Returns observations of `state`.

    Query keys prefixed with `'nondim_'` are served in simulation units, and
    other keys in physical units, with `Field` entries of their queries
    nondimensionalized before evaluation. The `'diagnostics'` key serves
    tendency diagnostics; query them as `'nondim_diagnostics'` unless their
    names have physical units in `units_mapping`. Observing does not change
    the state.

    Args:
      state: State to observe.
      queries: Queries keyed by operator name or `'diagnostics'`.
      forcings: Dynamic inputs read by operators.

    Returns:
      Observations keyed like `queries`.
    """
    dim_queries = {}
    nondim_queries = {}
    for k, query in queries.items():
      if k.startswith(NONDIM_PREFIX):
        nondim_queries[k.removeprefix(NONDIM_PREFIX)] = query
      else:
        dim_queries[k] = self.units.nondim_query(query)
    outputs = {}
    if dim_queries:
      observed = self._observe_nondim(state, dim_queries, forcings)
      for k, obs in observed.items():
        outputs[k] = self.units.redimensionalize(obs)
    if nondim_queries:
      observed = self._observe_nondim(state, nondim_queries, forcings)
      for k, obs in observed.items():
        outputs[NONDIM_PREFIX + k] = obs
    return {k: outputs[k] for k in queries}


@dataclasses.dataclass
class ModelComponents:
  """Components of a model built outside of `ModelConfig`.

  Temporary until learned physics, diagnostics and operators have their own
  configuration.

  Attributes:
    learned_physics: Maps nondimensional prognostics, including `time`, to
      tendencies of every other prognostic.
    tendency_diagnostics: Diagnostic modules called with the tendencies of
      every physics step.
    operators: Observation operators on nondimensional prognostics.
  """

  learned_physics: nnx.Module
  tendency_diagnostics: dict[str, diagnostics.DiagnosticModule] = (
      dataclasses.field(default_factory=dict)
  )
  operators: dict[str, observation_operators.ObservationOperatorABC] = (
      dataclasses.field(default_factory=dict)
  )


ComponentsFactory = Callable[
    [grids_lib.ModelGrids, timesteps_lib.ModelTimesteps, units.SimUnits],
    ModelComponents,
]


@dataclasses.dataclass
class ModelConfig:
  """Configuration of a hybrid atmosphere model.

  Parameters:
    timesteps: Model timesteps.
    grids: Model and dynamical core grids.
    dycore: Dynamical core.
    orography: Orography.
    tracers: Names of tracers in the prognostic state.
    prognostics_data_key: Key of the prognostics dataset read at
      initialization and of the operator observing prognostics.
    remat: Granularity of rematerialization in a model step.
  """

  timesteps: timesteps_lib.TimestepsConfig
  grids: grids_lib.GridsConfig
  dycore: dycore_lib.DycoreConfig
  orography: orography_lib.OrographyConfig = dataclasses.field(
      default_factory=orography_lib.OrographyConfig
  )
  tracers: list[str] = dataclasses.field(
      default_factory=lambda: ['specific_humidity']
  )
  prognostics_data_key: str = 'atmosphere_prognostics'
  remat: Remat = 'none'

  def __post_init__(self):
    _validate_remat(self.remat)

  def build(
      self,
      mesh: parallelism.Mesh,
      surface_data: xarray.Dataset,
      components: ComponentsFactory,
      rngs: nnx.Rngs,
  ) -> Model:
    """Builds the model.

    Args:
      mesh: Mesh for the model grids.
      surface_data: Dataset with orography on the model's nodal grid.
      components: Builds the components without configuration of their own.
      rngs: Random number generators for parameter initialization.

    Returns:
      The model.
    """
    sim_units = units.get_si_units()
    tracers = tuple(self.tracers)
    model_units = ModelUnits.create(sim_units, tracers)
    timesteps = self.timesteps.build()
    grids = self.grids.build(mesh)
    orography = self.orography.build(grids, surface_data, sim_units, rngs)
    dycore = self.dycore.build(
        grids, timesteps, orography.dycore, sim_units, tracers
    )
    built = components(grids, timesteps, sim_units)
    if self.prognostics_data_key in built.operators:
      raise ValueError(
          f'Operator key {self.prognostics_data_key!r} is reserved for the'
          ' prognostics operator.'
      )
    operators = {
        self.prognostics_data_key: (
            operator_utils.primitive_equations_state_operator(grids.model)
        )
    } | built.operators
    physics_step = physics_step_lib.PhysicsStep(
        learned_physics=nnx_adapter.NnxAdapter(built.learned_physics),
        dycore=dycore,
        timestep=timesteps.physics_timestep,
        tendency_diagnostics={
            k: nnx_adapter.NnxAdapter(d)
            for k, d in built.tendency_diagnostics.items()
        },
    )
    return Model(
        initializer=PrognosticsInitializer(
            data_key=self.prognostics_data_key,
            template=_prognostics_template(grids, tracers),
            units=model_units,
            mesh=grids.model.mesh,
        ),
        physics_step=physics_step,
        operators={
            k: nnx_adapter.NnxAdapter(op) for k, op in operators.items()
        },
        timesteps=timesteps,
        units=model_units,
        mesh=grids.model.mesh,
        remat=self.remat,
    )


def _prognostics_template(
    grids: grids_lib.ModelGrids, tracers: tuple[str, ...]
) -> dict[str, cx.Coordinate]:
  ylm_grid = grids.model.ylm_grid
  volume = cx.coords.compose(grids.levels, ylm_grid)
  volume_keys = ('divergence', 'vorticity', 'temperature', *tracers)
  return {'log_surface_pressure': ylm_grid} | {k: volume for k in volume_keys}
