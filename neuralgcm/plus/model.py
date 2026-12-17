"""Hybrid atmosphere model, whose state the caller holds."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import dataclasses
from typing import Literal, final, get_args

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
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
from neuralgcm.plus import random_processes as random_processes_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.core import contexts
from terrax.core import data_specs
from terrax.core import diagnostics
from terrax.core import functional_api
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]
Forcings = functional_api.DynamicInputs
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


# Granularity of rematerialization in `Model.advance`: nothing, every physics
# step, every aggregation interval, or the whole model timestep.
Remat = Literal['none', 'physics_step', 'aggregation', 'timestep']

# Key of the key of the random processes, in the randomness of a state.
_RNG = 'rng'

StepFn = Callable[['Model', functional_api.State], functional_api.State]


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


def _placeholder_prognostics(coords: Mapping[str, cx.Coordinate]) -> State:
  """Returns zero prognostics on `coords`, with a fixed `time`."""
  prognostics = {
      k: cx.field(jnp.zeros(c.shape, jnp.float32), c) for k, c in coords.items()
  }
  # coordax fields hold jax_datetime values, but its signature omits them.
  prognostics['time'] = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
  return prognostics


@final
class Model(functional_api.FunctionalModel):
  """Hybrid atmosphere model, which holds no state of a run.

  Usage::

    state = model.assimilate(model.initial_state(rng), inputs, forcings)
    state = model.advance(state, forcings)
    observations = model.observe(state, queries, forcings)

  The model implements terrax's `FunctionalModel`, so
  `terrax.core.functional_api.StatefulModel(model)` is a terrax model that
  terrax's trainer can run.

  A state is a `terrax.core.typing.SimulationState`. Its prognostics are the
  nondimensional prognostic fields, including `time`. Its diagnostics are the
  states of the tendency diagnostics by name. Its randomness has the key that
  `initial_state` was called with and the states of the random processes: of
  the physics step, of each operator and those shared by every component.

  Forcings are datasets of dynamic inputs, keyed like model inputs. Every
  component holds no state and is called with `terrax.core.contexts.Inputs`,
  whose context has the values it reads besides its fields: forcings at the
  time of the state, samples of random processes and values of the tendency
  diagnostics. Besides the samples of the shared random processes, each
  operator reads samples of its own random processes. The physics step does
  the same for learned physics, and the initializer samples those of its
  correction anew for each assimilation. Where a component's own random
  process has the name of a shared one, the component reads its own.
  """

  def __init__(
      self,
      *,
      initializer: initializers_lib.Initializer,
      prognostic_coords: Mapping[str, cx.Coordinate],
      physics_step: physics_step_lib.PhysicsStep,
      operators: Mapping[str, observation_operators.ObservationOperatorABC],
      operator_randomness: Mapping[
          str, Mapping[str, random_processes_lib.RandomProcess]
      ],
      timesteps: timesteps_lib.ModelTimesteps,
      units: model_units_lib.ModelUnits,
      mesh: parallelism.Mesh,
      shared_randomness: (
          Mapping[str, random_processes_lib.RandomProcess] | None
      ) = None,
      remat: Remat = 'none',
  ):
    """Initializes the model.

    Args:
      initializer: Computes initial prognostics from inputs.
      prognostic_coords: Coordinates of the prognostics that `initializer`
        returns, other than `time`. `initial_state` returns placeholders on
        them.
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
      shared_randomness: Random processes whose samples every component can
        read, keyed by the name of their sample. They advance with every
        physics step.
      remat: Granularity of rematerialization in `advance`.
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
    for name, operator in operators.items():
      functional_api.check_holds_no_state(operator, f'Operator {name!r}')
    self.initializer = initializer
    self.prognostic_coords = dict(prognostic_coords)
    self.physics_step = physics_step
    self.operators = nnx.data(dict(operators))
    self.operator_randomness = nnx.data(operator_randomness)
    self.shared_randomness = nnx.data(dict(shared_randomness))
    # Names in the order given, see `random_processes.in_order`.
    self._operator_names = tuple(operators)
    self._operator_randomness_names = {
        k: tuple(v) for k, v in operator_randomness.items()
    }
    self._shared_names = tuple(shared_randomness)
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
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Specs of the inputs that `assimilate` reads.

    Every variable is optional, since only the datasets that select the
    initializer are read, see `initializers.FirstSelectedInitializer`.
    """
    return jax.tree.map(
        data_specs.OptionalSpec,
        self.initializer.inputs_spec,
        is_leaf=lambda x: isinstance(x, data_specs.CoordSpec),
    )

  @property
  def dynamic_input_coords(self) -> dict[str, dict[str, cx.Coordinate]]:
    """Coordinates of the forcings read, by dataset and name, at one time."""
    return functional_api.read_dynamic_input_coords([self])

  def initial_state(self, rng: cx.Field) -> functional_api.State:
    """Returns a state to assimilate into.

    Args:
      rng: Key for random processes. It is split into keys for the physics
        step, the operators, the initializer and the shared random processes.
        The key of the operators is split across them in order, and the key
        of each component is split across its random processes in order.

    Returns:
      A state with placeholder prognostics, unconditional samples of the
      random processes and fresh tendency diagnostics.
    """
    physics_rng, operators_rng, _, shared_rng = _split(rng, 4)
    operator_rngs = _split(operators_rng, len(self.operators))
    shared_rngs = _split(shared_rng, len(self.shared_randomness))
    physics = self.physics_step.init_context(physics_rng)
    return typing.SimulationState(
        prognostics=_placeholder_prognostics(self.prognostic_coords),
        diagnostics=physics.tendency_diagnostics,
        randomness={
            _RNG: rng,
            'physics_step': physics.randomness,
            'operators': {
                k: random_processes_lib.initial_random_states(
                    random_processes_lib.in_order(
                        self.operator_randomness[k],
                        self._operator_randomness_names[k],
                    ),
                    key,
                )
                for k, key in zip(self._operator_names, operator_rngs)
            },
            'shared': {
                # Split as for a group of one process, so samples match those
                # of the process in a terrax model.
                k: random_processes_lib.initial_random_states(
                    {k: self.shared_randomness[k]}, key
                )[k]
                for k, key in zip(self._shared_names, shared_rngs)
            },
        },
    )

  def assimilate(
      self,
      state: functional_api.State,
      inputs: typing.Observation,
      dynamic_inputs: Forcings,
  ) -> functional_api.State:
    """Returns the state of a run that starts from `inputs`.

    Only the key of the random processes is read from `state`. The returned
    state is `initial_state` of that key, with prognostics computed from
    `inputs`.

    Args:
      state: State whose random processes were sampled with the key to use.
      inputs: Input datasets read by the initializer.
      dynamic_inputs: Forcings covering the initial time, read by learned
        components of the initializer.

    Returns:
      The initial state of the run.
    """
    rng = state.randomness[_RNG]
    _, _, initializer_rng, _ = _split(rng, 4)
    fresh = self.initial_state(rng)
    prognostics = self.initializer(
        inputs,
        dynamic_inputs,
        contexts.Context(
            randomness=self._shared_samples(fresh),
            diagnostics=self.diagnostic_values(fresh),
        ),
        initializer_rng,
    )
    return dataclasses.replace(fresh, prognostics=prognostics)

  def diagnostic_values(self, state: functional_api.State) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    return self.physics_step.diagnostic_values(self._physics_context(state))

  def _physics_context(
      self, state: functional_api.State
  ) -> physics_step_lib.PhysicsStepContext:
    return physics_step_lib.PhysicsStepContext(
        randomness=state.randomness['physics_step'],
        tendency_diagnostics=state.diagnostics,
    )

  def _shared_samples(self, state: functional_api.State) -> State:
    return {
        k: p.value(state.randomness['shared'][k])
        for k, p in self.shared_randomness.items()
    }

  def _physics_step(
      self, state: functional_api.State, forcings: Forcings
  ) -> functional_api.State:
    randomness = state.randomness
    prognostics, physics = self.physics_step(
        state.prognostics,
        self._physics_context(state),
        forcings,
        self._shared_samples(state),
    )
    return typing.SimulationState(
        prognostics=prognostics,
        diagnostics=physics.tendency_diagnostics,
        randomness={
            _RNG: randomness[_RNG],
            'physics_step': physics.randomness,
            'operators': {
                k: {
                    name: process.advanced_state(
                        randomness['operators'][k][name]
                    )
                    for name, process in processes.items()
                }
                for k, processes in self.operator_randomness.items()
            },
            'shared': {
                k: p.advanced_state(randomness['shared'][k])
                for k, p in self.shared_randomness.items()
            },
        },
    )

  def advance(
      self, state: functional_api.State, dynamic_inputs: Forcings
  ) -> functional_api.State:
    """Returns `state` advanced by one model timestep.

    Random processes of operators and shared random processes advance with
    every physics step, like those of the physics step.

    Args:
      state: State to advance.
      dynamic_inputs: Forcings covering the timestep.

    Returns:
      The advanced state.
    """

    # The model is passed through nnx transforms rather than closed over,
    # because nnx transforms inside it refuse modules from outer traces.
    def physics_step(
        model: Model, state: functional_api.State
    ) -> functional_api.State:
      return model._physics_step(state, dynamic_inputs)  # pylint: disable=protected-access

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
      state: functional_api.State,
      queries: typing.Queries,
      forcings: Forcings,
  ) -> typing.Observation:
    prognostics = self.mesh.with_sharding_constraint(
        state.prognostics, 'vertical'
    )
    shared_samples = self._shared_samples(state)
    values = self.diagnostic_values(state)
    outputs = {}
    for k, query in queries.items():
      if k in self.operators:
        operator = self.operators[k]
        random_states = state.randomness['operators'][k]
        own_samples = {
            name: process.value(random_states[name])
            for name, process in self.operator_randomness[k].items()
        }
        context = contexts.Context(
            # Only the forcings this operator reads, so that observing with
            # one operator does not need the forcings of the others.
            dynamic_inputs=functional_api.sliced_dynamic_inputs(
                [operator], forcings, prognostics['time']
            ),
            randomness=shared_samples | own_samples,
            diagnostics=values,
        )
        outputs[k] = operator.observe_with_inputs(
            contexts.Inputs(prognostics, context), query
        )
      elif k == DIAGNOSTICS_KEY:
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
      state: functional_api.State,
      queries: typing.Queries,
      dynamic_inputs: Forcings,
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
      dynamic_inputs: Forcings read by operators.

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
      observed = self._observe_nondim(state, dim_queries, dynamic_inputs)
      for k, obs in observed.items():
        outputs[k] = self.units.redimensionalize(obs)
    if nondim_queries:
      observed = self._observe_nondim(state, nondim_queries, dynamic_inputs)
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
      components, keyed by the name of their sample.
  """

  learned_physics: transforms.TransformABC
  learned_physics_randomness: dict[str, random_processes_lib.RandomProcess]
  tendency_diagnostics: dict[str, diagnostics.FunctionalDiagnostic] = (
      dataclasses.field(default_factory=dict)
  )
  operators: dict[str, observation_operators.ObservationOperatorABC] = (
      dataclasses.field(default_factory=dict)
  )
  operator_randomness: dict[
      str, dict[str, random_processes_lib.RandomProcess]
  ] = dataclasses.field(default_factory=dict)
  assimilation_corrections: dict[
      str, initializers_lib.AssimilationCorrection
  ] = dataclasses.field(default_factory=dict)
  shared_randomness: dict[str, random_processes_lib.RandomProcess] = (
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
      step, in the order they are computed. A diagnostic's values are read
      by operators and by the diagnostics after it.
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
        prognostic_coords=_prognostics_template(grids, tracers),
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
