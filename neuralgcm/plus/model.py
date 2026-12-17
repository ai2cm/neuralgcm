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
from neuralgcm.plus import shared_values as shared_values_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
from neuralgcm.plus.terrax_pending import diagnostics as pending_diagnostics
import numpy as np
from terrax.core import data_specs
from terrax.core import module_utils
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]
Forcings = shared_values_lib.Forcings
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
class ModelContext:
  """Auxiliary state of a `Model`, opaque outside of it."""

  physics_step: physics_step_lib.PhysicsStepContext
  operator_randomness: dict[
      str, dict[str, pending_random_processes.VectorizedRandomFieldState]
  ]
  shared_randomness: dict[
      str, pending_random_processes.VectorizedRandomFieldState
  ]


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

    state = model.initial_state(inputs, rng)
    state = model.step(state, forcings)
    observations = model.observe(state, queries, forcings)

  Forcings are datasets of dynamic inputs, keyed like model inputs. The model
  holds the state that changes during a run and passes each component the
  values it reads by name, see `shared_values`: forcings at the time of the
  state, samples of its shared random processes and values of the tendency
  diagnostics. Every component is called directly, holds no state and reads
  named values from its inputs. Besides the shared values, each operator
  reads samples of its own random processes, which the model holds with
  their states. The physics step does the same for learned physics, and the
  initializer samples those of its correction anew for each initial state.
  """

  def __init__(
      self,
      *,
      initializer: initializers_lib.Initializer,
      physics_step: physics_step_lib.PhysicsStep,
      operators: Mapping[str, observation_operators.ObservationOperatorABC],
      operator_randomness: Mapping[
          str, Mapping[str, shared_values_lib.SharedRandomProcess]
      ],
      timesteps: timesteps_lib.ModelTimesteps,
      units: model_units_lib.ModelUnits,
      mesh: parallelism.Mesh,
      shared_randomness: (
          Mapping[str, shared_values_lib.SharedRandomProcess] | None
      ) = None,
      remat: Remat = 'none',
  ):
    """Initializes the model.

    Args:
      initializer: Computes initial prognostics from inputs.
      physics_step: Advances prognostics by one physics timestep.
      operators: Observation operators evaluated on nondimensional
        prognostics, keyed by dataset name.
      operator_randomness: Random processes of operators, by operator key and
        the name of the sample only that operator reads. They advance with
        every physics step.
      timesteps: Model timesteps.
      units: Units of the model.
      mesh: Mesh constraining the sharding of prognostics passed to
        operators. Other arrays are sharded by the meshes of the components
        that compute them, such as the grids' spherical harmonic transforms.
      shared_randomness: Random processes whose samples are shared values,
        keyed by the name of their sample. They advance with every physics
        step.
      remat: Granularity of rematerialization in `step`.
    """
    _validate_remat(remat)
    _check_operator_keys(operators)
    shared_randomness = shared_randomness or {}
    if unknown := set(operator_randomness) - set(operators):
      raise ValueError(
          f'Random processes are given for operators {sorted(unknown)} that'
          f' the model does not have, available: {sorted(operators)}.'
      )
    operator_randomness = {
        k: dict(operator_randomness.get(k, {})) for k in operators
    }
    available = physics_step.check_shared_keys(shared_randomness)
    # Also raises if two components declare a forcing differently.
    forcings = shared_values_lib.forcing_names(
        [*physics_step.components(), *operators.values(), initializer]
    )
    shared_values_lib.check_disjoint_names(available, forcings, 'forcings')
    for name, operator in operators.items():
      component = f'Operator {name!r}'
      own = operator_randomness[name]
      shared_values_lib.check_holds_no_state(operator, component)
      shared_values_lib.check_disjoint_names(
          available | forcings, own, component
      )
      shared_values_lib.check_shared_keys(
          operator, available | set(own), component
      )
    initializer.check_shared_keys(available)
    self.initializer = initializer
    self.physics_step = physics_step
    self.operators = nnx.data(dict(operators))
    self.operator_randomness = nnx.data(operator_randomness)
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
    readers = module_utils.retrieve_subclass_modules(
        self, shared_values_lib.ForcingValueFeatures
    )
    return operator_utils.merge_inputs_specs(*(r.inputs_spec for r in readers))

  @property
  def forcing_coords(self) -> dict[str, dict[str, cx.Coordinate]]:
    """Coordinates of the forcings read, by dataset and name, at one time."""
    coords: dict[str, dict[str, cx.Coordinate]] = {}
    for reader in module_utils.retrieve_subclass_modules(
        self, shared_values_lib.ForcingValueFeatures
    ):
      dataset = coords.setdefault(reader.observation_key, {})
      for name, coord in reader.keys_to_coords.items():
        if dataset.setdefault(name, coord) != coord:
          raise ValueError(
              f'Forcing {name!r} of dataset {reader.observation_key!r} is read'
              f' with coordinates {dataset[name]} and {coord}.'
          )
    return coords

  def initial_state(
      self, inputs: dict[str, State], forcings: Forcings, rng: cx.Field
  ) -> ModelState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the initializer.
      forcings: Dynamic inputs covering the initial time, read by learned
        components of the initializer.
      rng: Key for random processes. It is split into keys for the physics
        step, the operators, the initializer and the shared random processes.
        The key of the operators is split across them in order, and the key
        of each component is split across its random processes in order.

    Returns:
      The initial state.
    """
    _, _, initializer_rng, _ = _split(rng, 4)
    context = self.initial_context(rng)
    prognostics = self.initializer(
        inputs, forcings, self._shared_values(context), initializer_rng
    )
    return ModelState(prognostics, context)

  def initial_context(self, rng: cx.Field) -> ModelContext:
    """Returns the context of an initial state, which reads no inputs.

    Args:
      rng: The key passed to `initial_state`.

    Returns:
      Unconditional samples of the random processes and fresh tendency
      diagnostics.
    """
    physics_rng, operators_rng, _, shared_rng = _split(rng, 4)
    operator_rngs = _split(operators_rng, len(self.operators))
    shared_rngs = _split(shared_rng, len(self.shared_randomness))
    return ModelContext(
        physics_step=self.physics_step.init_context(physics_rng),
        operator_randomness={
            k: shared_values_lib.initial_random_states(
                self.operator_randomness[k], key
            )
            for k, key in zip(self.operators, operator_rngs)
        },
        shared_randomness={
            # Split as for a group of one process, so samples match those
            # of the process in a terrax model.
            k: shared_values_lib.initial_random_states({k: process}, key)[k]
            for (k, process), key in zip(
                self.shared_randomness.items(), shared_rngs
            )
        },
    )

  def _random_samples(self, context: ModelContext) -> State:
    return {
        k: p.value(context.shared_randomness[k])
        for k, p in self.shared_randomness.items()
    }

  def _shared_values(self, context: ModelContext) -> State:
    return shared_values_lib.merge_shared_values(
        self._random_samples(context),
        self.physics_step.diagnostic_values(context.physics_step),
        'tendency diagnostics',
    )

  def _physics_step(self, state: ModelState, forcings: Forcings) -> ModelState:
    context = state.context
    prognostics, physics_context = self.physics_step(
        state.prognostics,
        context.physics_step,
        forcings,
        self._random_samples(context),
    )
    return ModelState(
        prognostics,
        ModelContext(
            physics_step=physics_context,
            operator_randomness={
                k: {
                    name: process.advanced_state(
                        context.operator_randomness[k][name]
                    )
                    for name, process in processes.items()
                }
                for k, processes in self.operator_randomness.items()
            },
            shared_randomness={
                k: p.advanced_state(context.shared_randomness[k])
                for k, p in self.shared_randomness.items()
            },
        ),
    )

  def step(self, state: ModelState, forcings: Forcings) -> ModelState:
    """Returns `state` advanced by one model timestep.

    Random processes of operators and shared random processes advance with
    every physics step, like those of the physics step.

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
    shared = self._shared_values(state.context)
    outputs = {}
    for k, query in queries.items():
      if k in self.operators:
        operator = self.operators[k]
        random_states = state.context.operator_randomness[k]
        # Only the forcings this operator reads, so that observing with one
        # operator does not need the forcings of the others.
        named = (
            shared
            | {
                name: process.value(random_states[name])
                for name, process in self.operator_randomness[k].items()
            }
            | shared_values_lib.forcing_values(
                [operator], forcings, prognostics['time']
            )
        )
        shared_values_lib.check_not_prognostics(prognostics, named)
        outputs[k] = operator.observe(
            shared_values_lib.with_named_values(operator, prognostics, named),
            query,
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
    learned_physics: Maps nondimensional prognostics, including `time`, and
      named values to tendencies of every other prognostic.
    learned_physics_randomness: Random processes only learned physics reads,
      keyed by the name of their sample.
    tendency_diagnostics: Diagnostics updated from the tendencies of every
      physics step, in order.
    operators: Observation operators on nondimensional prognostics.
    operator_randomness: Random processes of operators, by operator key and
      the name of the sample.
    assimilation_corrections: Learned corrections of assimilation sources,
      keyed by source name.
    shared_randomness: Random processes whose samples are shared by several
      components, keyed by the name of their sample, see `shared_values`.
  """

  learned_physics: nnx.Module
  learned_physics_randomness: dict[str, shared_values_lib.SharedRandomProcess]
  tendency_diagnostics: dict[str, pending_diagnostics.FunctionalDiagnostic] = (
      dataclasses.field(default_factory=dict)
  )
  operators: dict[str, observation_operators.ObservationOperatorABC] = (
      dataclasses.field(default_factory=dict)
  )
  operator_randomness: dict[
      str, dict[str, shared_values_lib.SharedRandomProcess]
  ] = dataclasses.field(default_factory=dict)
  assimilation_corrections: dict[
      str, initializers_lib.AssimilationCorrection
  ] = dataclasses.field(default_factory=dict)
  shared_randomness: dict[str, shared_values_lib.SharedRandomProcess] = (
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
      step, in the order they are computed. A diagnostic's values are shared
      with operators and with the diagnostics after it.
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
        shared_randomness=self.shared_randomness,
        rngs=rngs,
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
    # Built before the features, which read their sample shapes.
    shared_randomness = feature_parts.shared_randomness
    features = features_lib.build_features(self.features, feature_parts)
    operator_randomness = {
        k: op.build_randomness(feature_parts)
        for k, op in self.operators.items()
    }
    operators = {
        k: op.build(k, features, feature_parts, operator_randomness[k])
        for k, op in self.operators.items()
    }
    tendency_diagnostics = {}
    for name, selector in self.tendency_diagnostics.items():
      diagnostic = selector.build(feature_parts, operators)
      tendency_diagnostics[name] = diagnostic
      operators |= selector.build_observers(diagnostic)
    randomness = self.learned_physics.build_randomness(feature_parts)
    return _ModelComponents(
        learned_physics=self.learned_physics.build(
            features, feature_parts, randomness
        ),
        learned_physics_randomness=randomness,
        tendency_diagnostics=tendency_diagnostics,
        operators=operators,
        operator_randomness=operator_randomness,
        assimilation_corrections={
            name: correction
            for name, source in self.assimilation_sources.items()
            if (correction := source.build_correction(features, feature_parts))
            is not None
        },
        shared_randomness=shared_randomness,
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
        randomness=components.learned_physics_randomness,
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
        operator_randomness=components.operator_randomness,
        timesteps=parts.timesteps,
        units=parts.units,
        mesh=grids.model.mesh,
        shared_randomness=components.shared_randomness,
        remat=self.remat,
    )


def _prognostics_template(
    grids: grids_lib.ModelGrids, tracers: tuple[str, ...]
) -> dict[str, cx.Coordinate]:
  ylm_grid = grids.model.ylm_grid
  volume = cx.coords.compose(grids.levels, ylm_grid)
  volume_keys = ('divergence', 'vorticity', 'temperature', *tracers)
  return {'log_surface_pressure': ylm_grid} | {k: volume for k in volume_keys}
