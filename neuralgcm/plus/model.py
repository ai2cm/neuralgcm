"""Hybrid atmosphere model with explicit state."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import dataclasses
from typing import Literal, final, get_args

import coordax as cx
from flax import nnx
import jax
from neuralgcm.base import operator_utils
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import initializers as initializers_lib
from neuralgcm.plus import learned_physics as learned_physics_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import model_units as model_units_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import physics_step as physics_step_lib
from neuralgcm.plus import simulation_state as simulation_state_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.core import data_specs
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import random_processes
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]
Forcings = simulation_state_lib.Forcings
NONDIM_PREFIX = model_units_lib.NONDIM_PREFIX
DIAGNOSTICS_KEY = 'diagnostics'


def _check_operator_keys(keys: Iterable[str]) -> None:
  """Raises if any operator key is reserved for the model's own outputs."""
  if reserved := [
      k for k in keys if k.startswith(NONDIM_PREFIX) or k == DIAGNOSTICS_KEY
  ]:
    raise ValueError(
        f'Operator keys must not start with {NONDIM_PREFIX!r} or be'
        f' {DIAGNOSTICS_KEY!r}, got {reserved}.'
    )


# Granularity of rematerialization in `Model.step`: nothing, every physics
# step, every aggregation interval, or the whole model timestep.
Remat = Literal['none', 'physics_step', 'aggregation', 'timestep']


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ModelState:
  """Complete state of a `Model`.

  Attributes:
    prognostics: Nondimensional prognostic fields, including `time`.
    context: Simulation state of the model's modules, such as random process
      samples and diagnostic accumulators, to be passed back to the model
      unchanged.
  """

  prognostics: State
  context: simulation_state_lib.SimulationState


StepFn = Callable[['Model', ModelState], ModelState]


def _repeat(fn: StepFn, n: int) -> StepFn:
  """Returns `fn` applied `n` times, broadcasting the (unmutated) model."""
  if n == 1:
    return fn
  return nnx.scan(fn, length=n, in_axes=(None, nnx.Carry), out_axes=nnx.Carry)


def _split(rng: cx.Field, n: int) -> tuple[cx.Field, ...]:
  """Returns `n` keys split from `rng`."""
  if not n:
    return ()
  return cx.cmap(lambda k: tuple(jax.random.split(k, n)))(rng)


def _validate_remat(remat: str):
  if remat not in get_args(Remat):
    raise ValueError(f'remat must be one of {get_args(Remat)}, got {remat!r}.')


def _maybe_remat(fn: StepFn, remat: bool) -> StepFn:
  return nnx.remat(fn) if remat else fn


@final
class Model(nnx.Module):
  """Hybrid atmosphere model advancing an explicit `ModelState`.

  Usage::

    state = model.initial_state(inputs, forcings, rng)
    state = model.step(state, forcings)
    observations = model.observe(state, queries, forcings)

  The model's components are stateful terrax modules, which share state by
  holding the same module: a random process read by several components, or a
  tendency diagnostic read by an operator. The model keeps their simulation
  state in `ModelState.context` instead. Each call merges the context into a
  copy of the model, runs the components on the copy and reads the context
  back, see `simulation_state`, so the model itself is not mutated.

  Forcings are datasets of dynamic inputs, keyed like model inputs. A call
  sets them on the dynamic input modules of the components it runs: those of
  the physics step, of the operators queried or of the initializer.
  """

  def __init__(
      self,
      *,
      initializer: initializers_lib.Initializer,
      physics_step: physics_step_lib.PhysicsStep,
      operators: Mapping[str, typing.ObservationOperator],
      shared_randomness: Mapping[str, random_processes.RandomProcessModule],
      timesteps: timesteps_lib.ModelTimesteps,
      units: model_units_lib.ModelUnits,
      mesh: parallelism.Mesh,
      remat: Remat,
  ):
    """Initializes the model.

    Args:
      initializer: Computes initial prognostics from inputs.
      physics_step: Advances prognostics by one physics timestep.
      operators: Observation operators evaluated on nondimensional
        prognostics, keyed by dataset name.
      shared_randomness: Random processes that several components hold, by
        name. They are sampled from their own keys, see `initial_state`.
      timesteps: Model timesteps.
      units: Units of the model.
      mesh: Mesh constraining the sharding of prognostics passed to
        operators. Other arrays are sharded by the meshes of the components
        that compute them, such as the grids' spherical harmonic transforms.
      remat: Granularity of rematerialization in `step`.
    """
    _validate_remat(remat)
    _check_operator_keys(operators)
    self.initializer = initializer
    self.physics_step = physics_step
    self.operators = nnx.data(dict(operators))
    self.shared_randomness = nnx.data(dict(shared_randomness))
    self.timesteps = timesteps
    self.units = units
    self.mesh = mesh
    self.remat = remat

  @property
  def timestep(self) -> np.timedelta64:
    return self.timesteps.timestep

  @property
  def inputs_spec(
      self,
  ) -> dict[
      str,
      dict[str, data_specs.OptionalSpec[cx.Coordinate | data_specs.CoordSpec]],
  ]:
    """Specs of the inputs that `initial_state` reads.

    Every variable is optional, since only the datasets that select the
    initializer are read, see `initializers.FirstSelectedInitializer`.
    """
    return jax.tree.map(
        data_specs.OptionalSpec,
        self.initializer.inputs_spec,
        is_leaf=lambda x: isinstance(x, data_specs.CoordSpec),
    )

  @property
  def forcings_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Specs of the forcings that the model's components read."""
    return operator_utils.merge_inputs_specs(*(
        module.inputs_spec
        for module in module_utils.retrieve_subclass_modules(
            self, dynamic_io.DynamicInputModule
        )
    ))

  def initial_state(
      self, inputs: dict[str, State], forcings: Forcings, rng: cx.Field
  ) -> ModelState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the initializer.
      forcings: Dynamic inputs at the initial time, read by learned
        components of the initializer.
      rng: Key for random processes. It is split into keys for the physics
        step, the operators, the initializer and the shared random processes,
        and the keys of operators and shared random processes are split again
        across them in order. Each key is split across the random processes
        of its component. A process held by several components is sampled
        once: as a shared random process if it is one, or else by the first
        of the operators, the physics step and the initializer holding it.

    Returns:
      The initial state.
    """
    physics_rng, operators_rng, initializer_rng, shared_rng = _split(rng, 4)
    model = simulation_state_lib.bind(
        self, simulation_state_lib.simulation_state(self)
    )
    for diagnostic in module_utils.retrieve_subclass_modules(
        model, diagnostics.DiagnosticModule
    ):
      diagnostic.reset_diagnostic_state()
    sampled: set[int] = set()
    keyed_modules = [
        *zip(
            model.shared_randomness.values(),
            _split(shared_rng, len(model.shared_randomness)),
        ),
        *zip(
            model.operators.values(),
            _split(operators_rng, len(model.operators)),
        ),
        (model.physics_step, physics_rng),
        (model.initializer, initializer_rng),
    ]
    for module, key in keyed_modules:
      simulation_state_lib.sample_random_processes(module, key, sampled)
    simulation_state_lib.update_dynamic_inputs(model.initializer, forcings)
    prognostics = model.initializer(inputs)
    return ModelState(
        prognostics, simulation_state_lib.state_after_call(self, model)
    )

  def diagnostic_values(self, state: ModelState) -> State:
    """Returns nondimensional values of the tendency diagnostics of `state`."""
    model = simulation_state_lib.bind(self, state.context)
    return model.physics_step.diagnostic_values()

  def _physics_step(self, state: ModelState, forcings: Forcings) -> ModelState:
    model = simulation_state_lib.bind(self, state.context)
    simulation_state_lib.update_dynamic_inputs(model.physics_step, forcings)
    prognostics = model.physics_step(state.prognostics)
    # Not those only the initializer holds, which no step reads.
    stepped = (model.physics_step, model.operators, model.shared_randomness)
    for process in module_utils.retrieve_subclass_modules(
        stepped, random_processes.RandomProcessModule
    ):
      process.advance()
    return ModelState(
        prognostics, simulation_state_lib.state_after_call(self, model)
    )

  def step(self, state: ModelState, forcings: Forcings) -> ModelState:
    """Returns `state` advanced by one model timestep.

    Every random process of the model advances once per physics step, at
    its end, so it takes one value per physics step.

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
    model = simulation_state_lib.bind(self, state.context)
    outputs = {}
    for k, query in queries.items():
      if k in model.operators:
        operator = model.operators[k]
        simulation_state_lib.update_dynamic_inputs(operator, forcings)
        outputs[k] = operator.observe(prognostics, query)
      elif k == DIAGNOSTICS_KEY:
        operator = observation_operators.DataObservationOperator(
            model.physics_step.diagnostic_values()
        )
        outputs[k] = operator.observe({}, query)
      else:
        raise ValueError(
            f'No observation operator for key {k!r}, available:'
            f' {sorted([*self.operators, DIAGNOSTICS_KEY])}.'
        )
    # The state after observing is dropped; this raises if a constant changed.
    simulation_state_lib.state_after_call(self, model)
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
      forcings: Dynamic inputs read by the operators queried.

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


@dataclasses.dataclass(frozen=True)
class _ModelParts:
  """Built pieces of a model that its components are built from.

  Attributes:
    feature_parts: Parts that features and other components are built
      from, such as grids and orography.
    timesteps: Model timesteps.
    units: Units of the model.
    dycore: Dynamical core.
  """

  feature_parts: features_lib.FeatureParts
  timesteps: timesteps_lib.ModelTimesteps
  units: model_units_lib.ModelUnits
  dycore: dycore_lib.DynamicalCore

  @property
  def grids(self) -> grids_lib.ModelGrids:
    return self.feature_parts.grids

  @property
  def sim_units(self) -> units.SimUnits:
    return self.feature_parts.sim_units

  @property
  def tracers(self) -> tuple[str, ...]:
    return self.feature_parts.tracers


@dataclasses.dataclass
class _ModelComponents:
  """Learned and diagnostic components of a model, see `ModelConfig._assemble`.

  Attributes:
    learned_physics: Maps nondimensional prognostics, including `time`, to
      tendencies of every other prognostic.
    tendency_diagnostics: Diagnostic modules called with the tendencies of
      every physics step, in order.
    operators: Observation operators on nondimensional prognostics.
    assimilation_corrections: Learned corrections of assimilation sources,
      keyed by source name.
    shared_randomness: Random processes that several components hold, by
      name.
  """

  learned_physics: nnx.Module
  tendency_diagnostics: dict[str, diagnostics.DiagnosticModule] = (
      dataclasses.field(default_factory=dict)
  )
  operators: dict[str, typing.ObservationOperator] = dataclasses.field(
      default_factory=dict
  )
  assimilation_corrections: dict[
      str, initializers_lib.AssimilationCorrection
  ] = dataclasses.field(default_factory=dict)
  shared_randomness: dict[str, random_processes.RandomProcessModule] = (
      dataclasses.field(default_factory=dict)
  )


@dataclasses.dataclass
class ModelConfig:
  """Configuration of a hybrid atmosphere model.

  Parameters:
    timesteps: Model timesteps.
    grids: Model and dynamical core grids.
    dycore: Dynamical core.
    learned_physics: Learned tendencies of the prognostics.
    orography: Orography.
    tracers: Names of tracers in the prognostic state.
    features: Features read by learned components, by name, see `features`.
    shared_randomness: Random processes whose samples several components
      read, by sample name. Each advances once per physics step.
    tendency_diagnostics: Diagnostics of the tendencies of every physics
      step, in the order they are computed. Diagnostics that read operators
      must come after those that do not, whose values operators may read.
    operators: Observation operators, by dataset key.
    prognostics_data_key: Key of the prognostics dataset read at
      initialization and of the operator observing prognostics.
    assimilation_sources: Sources of data the initial state can be derived
      from, keyed by name in order of preference. A source is used if its
      dataset is in the inputs, unless the prognostics dataset is.
    remat: Granularity of rematerialization in a model step.
  """

  timesteps: timesteps_lib.TimestepsConfig
  grids: grids_lib.GridsConfig
  dycore: dycore_lib.DycoreConfig
  learned_physics: learned_physics_lib.LearnedPhysicsConfig
  orography: orography_lib.OrographyConfig = dataclasses.field(
      default_factory=orography_lib.OrographyConfig
  )
  tracers: list[str] = dataclasses.field(
      default_factory=lambda: ['specific_humidity']
  )
  features: dict[str, features_lib.FeatureSelector] = dataclasses.field(
      default_factory=dict
  )
  shared_randomness: dict[str, features_lib.RandomFieldConfig] = (
      dataclasses.field(default_factory=dict)
  )
  tendency_diagnostics: dict[
      str, tendency_diagnostics_lib.TendencyDiagnosticSelector
  ] = dataclasses.field(default_factory=dict)
  operators: dict[str, operators_lib.OperatorSelector] = dataclasses.field(
      default_factory=dict
  )
  prognostics_data_key: str = 'atmosphere_prognostics'
  assimilation_sources: dict[str, initializers_lib.AssimilationSourceConfig] = (
      dataclasses.field(default_factory=dict)
  )
  remat: Remat = 'none'

  def __post_init__(self):
    _validate_remat(self.remat)
    observed = [
        k for d in self.tendency_diagnostics.values() for k in d.operator_keys
    ]
    keys = [*self.operators, *observed, self.prognostics_data_key]
    _check_operator_keys(keys)
    if duplicates := sorted({k for k in keys if keys.count(k) > 1}):
      raise ValueError(
          f'Operator keys {duplicates} are used more than once, by operators,'
          ' diagnostics observed as operators or the prognostics operator.'
      )
    reads_operators = False
    for name, diagnostic in self.tendency_diagnostics.items():
      if unknown := sorted(
          set(diagnostic.reads_operators) - set(self.operators)
      ):
        raise ValueError(
            f'Tendency diagnostic {name!r} reads operators {unknown},'
            f' available: {sorted(self.operators)}.'
        )
      if reads_operators and not diagnostic.reads_operators:
        raise ValueError(
            f'Tendency diagnostic {name!r} reads no operator, so it must come'
            ' before the tendency diagnostics that read operators, which may'
            ' read its values.'
        )
      reads_operators = reads_operators or bool(diagnostic.reads_operators)

  def build(
      self,
      mesh: parallelism.Mesh,
      data: model_data_lib.ModelData,
      rngs: nnx.Rngs,
  ) -> Model:
    """Builds the model.

    Args:
      mesh: Mesh for the model grids.
      data: Values derived from data, on the model's grids.
      rngs: Random number generators for parameter initialization.

    Returns:
      The model.
    """
    parts = self._build_parts(mesh, data, rngs)
    return self._assemble(parts, self._build_components(parts))

  def _build_parts(
      self,
      mesh: parallelism.Mesh,
      data: model_data_lib.ModelData,
      rngs: nnx.Rngs,
  ) -> _ModelParts:
    """Builds the pieces of the model that components are built from.

    Args:
      mesh: Mesh for the model grids.
      data: Values derived from data, on the model's grids.
      rngs: Random number generators for parameter initialization.

    Returns:
      The parts.
    """
    sim_units = units.get_si_units()
    tracers = tuple(self.tracers)
    timesteps = self.timesteps.build()
    grids = self.grids.build(mesh)
    data.check_grid(grids.model.lon_lat_grid)
    orography = self.orography.build(grids, data, sim_units, rngs)
    dycore = self.dycore.build(
        grids, timesteps, orography.dycore, sim_units, tracers
    )
    feature_parts = features_lib.FeatureParts(
        grids=grids,
        orography=orography,
        data=data,
        sim_units=sim_units,
        tracers=tracers,
        physics_timestep=timesteps.physics_timestep,
        rngs=rngs,
        shared_randomness=self.shared_randomness,
    )
    return _ModelParts(
        feature_parts=feature_parts,
        timesteps=timesteps,
        units=model_units_lib.ModelUnits.create(sim_units, tracers),
        dycore=dycore,
    )

  def _build_components(self, parts: _ModelParts) -> _ModelComponents:
    """Builds the configured learned and diagnostic components.

    Args:
      parts: Parts of the model, see `_build_parts`.

    Returns:
      The components.
    """
    feature_parts = parts.feature_parts
    features = features_lib.build_features(self.features, feature_parts)
    # Operators hold the diagnostics they read, and diagnostics the operators
    # they read, so diagnostics reading no operator are built first.
    tendency_diagnostics = {
        name: selector.build(feature_parts, {})
        for name, selector in self.tendency_diagnostics.items()
        if not selector.reads_operators
    }
    operators: dict[str, typing.ObservationOperator] = {
        k: op.build(k, features, feature_parts, tendency_diagnostics)
        for k, op in self.operators.items()
    }
    tendency_diagnostics |= {
        name: selector.build(feature_parts, operators)
        for name, selector in self.tendency_diagnostics.items()
        if selector.reads_operators
    }
    observers: dict[str, typing.ObservationOperator] = {}
    for name, selector in self.tendency_diagnostics.items():
      observers |= selector.build_observers(tendency_diagnostics[name])
    return _ModelComponents(
        learned_physics=self.learned_physics.build(features, feature_parts),
        tendency_diagnostics=tendency_diagnostics,
        operators=operators | observers,
        assimilation_corrections={
            name: correction
            for name, source in self.assimilation_sources.items()
            if (correction := source.build_correction(features, feature_parts))
            is not None
        },
        shared_randomness=dict(feature_parts.shared_randomness),
    )

  def _assemble(
      self, parts: _ModelParts, components: _ModelComponents
  ) -> Model:
    """Builds the model from its parts and components.

    Args:
      parts: Parts of the model, see `_build_parts`.
      components: Learned and diagnostic components, such as those of
        `_build_components`.

    Returns:
      The model.
    """
    grids = parts.grids
    tracers = parts.tracers
    # Components built from this config pass the checks below by
    # construction; they guard components built otherwise, such as in tests.
    if self.prognostics_data_key in components.operators:
      raise ValueError(
          f'Operator key {self.prognostics_data_key!r} is reserved for the'
          ' prognostics operator.'
      )
    operators = {
        self.prognostics_data_key: (
            operator_utils.primitive_equations_state_operator(grids.model)
        )
    } | components.operators
    physics_step = physics_step_lib.PhysicsStep(
        learned_physics=components.learned_physics,
        dycore=parts.dycore,
        timestep=parts.timesteps.physics_timestep,
        tendency_diagnostics=components.tendency_diagnostics,
    )
    corrections = components.assimilation_corrections
    if unknown := set(corrections) - set(self.assimilation_sources):
      raise ValueError(
          f'Assimilation corrections {sorted(unknown)} have no assimilation'
          f' source, available: {sorted(self.assimilation_sources)}.'
      )
    initializer = initializers_lib.FirstSelectedInitializer([
        initializers_lib.PrognosticsInitializer(
            data_key=self.prognostics_data_key,
            template=_prognostics_template(grids, tracers),
            units=parts.units,
            mesh=grids.model.mesh,
        ),
        *(
            source.build(
                tracers=tracers,
                grids=grids,
                orography=parts.feature_parts.orography.model,
                units=parts.units,
                correction=corrections.get(name),
            )
            for name, source in self.assimilation_sources.items()
        ),
    ])
    return Model(
        initializer=initializer,
        physics_step=physics_step,
        operators=operators,
        shared_randomness=components.shared_randomness,
        timesteps=parts.timesteps,
        units=parts.units,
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
