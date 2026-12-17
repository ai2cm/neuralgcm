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
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import water_budget as water_budget_lib
import numpy as np
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]
Forcings = features_lib.Forcings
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

  Everything but `prognostics` is created by `Model.initial_state` and
  returned by `Model.step`, to be passed back to the model unchanged.

  Attributes:
    prognostics: Nondimensional prognostic fields, including `time`.
    physics_step: State of the physics step: the random fields of learned
      physics and the diagnostics of the water budget.
    operator_randomness: States of the random fields of each operator.
    shared_randomness: States of the shared random fields.
  """

  prognostics: State
  physics_step: physics_step_lib.PhysicsStepState
  operator_randomness: dict[str, features_lib.RandomStates]
  shared_randomness: features_lib.RandomStates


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
  holds weights and no simulation state: every component is called with its
  inputs, the forcing variables it declares, sliced at the time of those
  inputs, samples of its own and of the shared random fields, and, for
  operators, the diagnostic values of the state.
  """

  def __init__(
      self,
      *,
      initializer: initializers_lib.Initializer,
      physics_step: physics_step_lib.PhysicsStep,
      operators: Mapping[str, operators_lib.Operator],
      timesteps: timesteps_lib.ModelTimesteps,
      units: model_units_lib.ModelUnits,
      mesh: parallelism.Mesh,
      shared_randomness: Mapping[str, features_lib.RandomField],
      remat: Remat,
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
      shared_randomness: Random fields whose samples several components
        read, keyed by the name of their sample. They advance with every
        physics step.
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
    return features_lib.forcings_spec([
        *self.initializer.forcing_reads,
        *self.physics_step.forcing_reads,
        *(r for op in self.operators.values() for r in op.forcing_reads),
    ])

  def initial_state(
      self, inputs: dict[str, State], forcings: Forcings, rng: cx.Field
  ) -> ModelState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the initializer.
      forcings: Forcing datasets covering the initial time, read by learned
        components of the initializer.
      rng: Key for random fields. It is split into keys for the physics
        step, the operators, the initializer and the shared random fields,
        and the keys of operators and shared random fields are split again
        across them in order.

    Returns:
      The initial state.
    """
    physics_rng, operators_rng, initializer_rng, shared_rng = _split(rng, 4)
    operator_rngs = _split(operators_rng, len(self.operators))
    shared_rngs = _split(shared_rng, len(self.shared_randomness))
    shared_randomness = {}
    for (k, field), key in zip(self.shared_randomness.items(), shared_rngs):
      shared_randomness |= features_lib.initial_random_states({k: field}, key)
    prognostics = self.initializer(
        inputs,
        forcings,
        initializer_rng,
        features_lib.random_samples(self.shared_randomness, shared_randomness),
    )
    return ModelState(
        prognostics=prognostics,
        physics_step=self.physics_step.initial_state(physics_rng),
        operator_randomness={
            k: features_lib.initial_random_states(op.randomness, key)
            for (k, op), key in zip(self.operators.items(), operator_rngs)
        },
        shared_randomness=shared_randomness,
    )

  def _shared_samples(self, state: ModelState) -> features_lib.Samples:
    return features_lib.random_samples(
        self.shared_randomness, state.shared_randomness
    )

  def _physics_step(self, state: ModelState, forcings: Forcings) -> ModelState:
    prognostics, physics_step_state = self.physics_step(
        state.prognostics,
        state.physics_step,
        forcings,
        self._shared_samples(state),
    )
    return ModelState(
        prognostics=prognostics,
        physics_step=physics_step_state,
        operator_randomness={
            k: features_lib.advanced_random_states(
                op.randomness, state.operator_randomness[k]
            )
            for k, op in self.operators.items()
        },
        shared_randomness=features_lib.advanced_random_states(
            self.shared_randomness, state.shared_randomness
        ),
    )

  def step(self, state: ModelState, forcings: Forcings) -> ModelState:
    """Returns `state` advanced by one model timestep.

    Random fields of operators and shared random fields advance with every
    physics step, after those of the physics step.

    Args:
      state: State to advance.
      forcings: Forcing datasets covering the timestep.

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
    shared_samples = self._shared_samples(state)
    diagnostics = self.physics_step.diagnostic_values(state.physics_step)
    outputs = {}
    for k, query in queries.items():
      if k in self.operators:
        operator = self.operators[k]
        outputs[k] = operator.observe(
            prognostics,
            features_lib.sliced_forcings(
                operator.forcing_reads, forcings, prognostics['time']
            ),
            shared_samples
            | features_lib.random_samples(
                operator.randomness, state.operator_randomness[k]
            ),
            diagnostics,
            query,
        )
      elif k == DIAGNOSTICS_KEY:
        outputs[k] = operators_lib.DiagnosticsOperator(diagnostics).observe(
            prognostics, {}, {}, diagnostics, query
        )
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
    nondimensionalized before evaluation. The `'diagnostics'` key serves the
    diagnostic values of the physics step; query them as `'nondim_diagnostics'` unless their
    names have physical units in `units_mapping`. Observing does not change
    the state.

    Args:
      state: State to observe.
      queries: Queries keyed by operator name or `'diagnostics'`.
      forcings: Forcing datasets read by operators.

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
    learned_physics: Maps nondimensional prognostics, including `time`, the
      forcing values it reads and samples of random fields to tendencies of
      every other prognostic.
    water_budget: Diagnoses the water budget of every physics step, if any.
    operators: Observation operators on nondimensional prognostics.
    assimilation_corrections: Learned corrections of assimilation sources,
      keyed by source name.
    shared_randomness: Random fields whose samples several components read,
      keyed by the name of their sample.
  """

  learned_physics: features_lib.Component
  water_budget: water_budget_lib.WaterBudget | None
  operators: dict[str, operators_lib.Operator]
  assimilation_corrections: dict[str, initializers_lib.AssimilationCorrection]
  shared_randomness: dict[str, features_lib.RandomField]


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
    water_budget: The water budget diagnosed in every physics step, if any.
      Operators that constrain precipitation or evaporation need it.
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
  water_budget: water_budget_lib.WaterBudgetConfig | None = None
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
    accumulation = None
    if self.water_budget is not None:
      accumulation = self.water_budget.accumulation
    observed = []
    if accumulation is not None and accumulation.observed_as is not None:
      observed.append(accumulation.observed_as)
    keys = [*self.operators, *observed, self.prognostics_data_key]
    _check_operator_keys(keys)
    if duplicates := sorted({k for k in keys if keys.count(k) > 1}):
      raise ValueError(
          f'Operator keys {duplicates} are used more than once, by operators,'
          ' the accumulation observed as an operator or the prognostics'
          ' operator.'
      )
    for name, selector in self.operators.items():
      if selector.operator.reads_water_budget and self.water_budget is None:
        raise ValueError(
            f'Operator {name!r} constrains the water budget, which needs'
            ' `water_budget` to be configured.'
        )
    if accumulation is not None:
      if accumulation.operator not in self.operators:
        raise ValueError(
            f'The accumulation reads operator {accumulation.operator!r},'
            f' available: {sorted(self.operators)}.'
        )
      randomness = self.operators[accumulation.operator].operator.randomness
      if randomness:
        raise ValueError(
            f'Operator {accumulation.operator!r} observes evaporation in the'
            ' physics step, so it cannot have random fields of its own,'
            f' {sorted(randomness)}; use shared randomness.'
        )
    readers = {
        'Learned physics': self.learned_physics.shared_randomness,
        **{
            f'Operator {k!r}': s.operator.shared_randomness
            for k, s in self.operators.items()
        },
        **{
            f'Assimilation correction {k!r}': s.correction.shared_randomness
            for k, s in self.assimilation_sources.items()
            if s.correction is not None
        },
    }
    for reader, names in readers.items():
      if unknown := [n for n in names if n not in self.shared_randomness]:
        raise ValueError(
            f'{reader} reads shared randomness {unknown} that is not defined,'
            f' available: {sorted(self.shared_randomness)}.'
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
    # Built first, since components read the shapes of their samples.
    shared_randomness = feature_parts.shared_randomness
    features = features_lib.build_features(self.features, feature_parts)
    operators = {
        k: op.build(k, features, feature_parts)
        for k, op in self.operators.items()
    }
    water_budget = None
    if self.water_budget is not None:
      water_budget = self.water_budget.build(feature_parts, operators)
      accumulation = self.water_budget.accumulation
      if accumulation is not None and accumulation.observed_as is not None:
        assert water_budget.accumulation is not None
        operators[accumulation.observed_as] = operators_lib.DiagnosticsOperator(
            water_budget.accumulation.value_names
        )
    return _ModelComponents(
        learned_physics=self.learned_physics.build(features, feature_parts),
        water_budget=water_budget,
        operators=operators,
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
    operators: dict[str, operators_lib.Operator] = {
        self.prognostics_data_key: operators_lib.PrognosticsOperator(
            operator_utils.primitive_equations_state_operator(grids.model)
        )
    }
    operators |= components.operators
    physics_step = physics_step_lib.PhysicsStep(
        learned_physics=components.learned_physics,
        dycore=parts.dycore,
        timestep=parts.timesteps.physics_timestep,
        water_budget=components.water_budget,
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
