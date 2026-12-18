"""Hybrid atmosphere model with explicit state.

The model advances an atmosphere with a dynamical core and learned physics,
and maps its state to observed variables with observation operators. See
`Model` for how it is used and `ModelConfig` for how it is configured.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
from typing import Literal, final, get_args

import coordax as cx
from flax import nnx
import jax
from neuralgcm.base import operator_utils
from neuralgcm.plus import assimilation as assimilation_lib
from neuralgcm.plus import atmosphere_step as atmosphere_step_lib
from neuralgcm.plus import build_context as build_context_lib
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import fixers as fixers_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import initializers as initializers_lib
from neuralgcm.plus import learned_physics as learned_physics_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import model_summary
from neuralgcm.plus import model_units as model_units_lib
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus import water_budget as water_budget_lib
import numpy as np
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import typing
from terrax.core import units

State = prognostics_lib.State
Forcings = forcings_lib.Forcings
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


# Granularity of rematerialization in `Model.step`: nothing, every atmosphere
# step, every aggregation interval, or the whole model timestep.
Remat = Literal['none', 'atmosphere_step', 'aggregation', 'timestep']


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ModelState:
  """Complete state of a `Model` at one time.

  Everything but `prognostics` is created by `Model.initial_state` and
  returned by `Model.step`, to be passed back to the model unchanged.

  Time convention: `prognostics` and `random_states` are snapshots at
  `prognostics['time']`. `water_budget` describes the atmosphere steps that
  led to that time: its rate is that of the step ending at it, and its
  accumulations cover intervals ending at it. An initial state has taken no
  step, so its water budget is zero.

  Attributes:
    prognostics: Nondimensional prognostic fields, including `time`.
    random_states: States of the random fields read while stepping or
      observing, by name.
    water_budget: Diagnostic state of the water budget, if it is diagnosed.
  """

  prognostics: State
  random_states: random_fields_lib.RandomStates
  water_budget: water_budget_lib.WaterBudgetState | None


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

    state = model.initial_state(inputs, forcings, rng)
    state = model.step(state, forcings)
    observations = model.observe(state, queries, forcings)

  Forcings are datasets of time-varying data the model reads but does not
  predict, keyed like model inputs. The model holds weights and no
  simulation state. Each of its learned components is called with its
  inputs and two side inputs the model prepares: the forcing variables the
  component declares, sliced at the time of its inputs, and samples of the
  random fields it declares. Operators are also given the diagnostic values
  of the state.

  One model timestep is `num_aggregation_steps * num_physics_steps`
  atmosphere steps, each of one physics timestep, see `timesteps`.
  """

  def __init__(
      self,
      *,
      initializer: initializers_lib.Initializer,
      atmosphere_step: atmosphere_step_lib.AtmosphereStep,
      operators: Mapping[str, operators_lib.Operator],
      random_fields: Mapping[str, random_fields_lib.RandomField],
      timesteps: timesteps_lib.ModelTimesteps,
      units: model_units_lib.ModelUnits,
      mesh: parallelism.Mesh,
      remat: Remat,
  ):
    """Initializes the model.

    Args:
      initializer: Computes initial prognostics from inputs.
      atmosphere_step: Advances prognostics by one physics timestep.
      operators: Observation operators evaluated on nondimensional
        prognostics, keyed by dataset name.
      random_fields: The random fields whose samples components read, by
        name. Their order determines their random keys, so it is part of
        what makes a run reproducible.
      timesteps: Model timesteps.
      units: Units of the model.
      mesh: Mesh constraining the sharding of prognostics passed to
        operators. Other arrays are sharded by the meshes of the components
        that compute them, such as the grids' spherical harmonic transforms.
      remat: Granularity of rematerialization in `step`.
    """
    _validate_remat(remat)
    _check_operator_keys(operators)
    readers = {
        'The initializer': initializer.random_fields,
        'The atmosphere step': atmosphere_step.random_fields,
    } | {f'Operator {k!r}': op.random_fields for k, op in operators.items()}
    for reader, names in readers.items():
      random_fields_lib.check_random_fields(reader, names, random_fields)
    self.initializer = initializer
    self.atmosphere_step = atmosphere_step
    self.operators = nnx.data(dict(operators))
    self.random_fields = nnx.data(dict(random_fields))
    # nnx sorts the keys of a module's dicts when it clones or jits it, so
    # the order that assigns random keys is kept apart from the dict.
    self._random_field_names = tuple(random_fields)
    self.timesteps = timesteps
    self.units = units
    self.mesh = mesh
    self.remat = remat
    # Random fields read only by the initializer are sampled once and are
    # not part of the model state.
    read_after_initialization = {
        *atmosphere_step.random_fields,
        *(name for op in operators.values() for name in op.random_fields),
    }
    self._stepped_random_fields = tuple(
        k for k in random_fields if k in read_after_initialization
    )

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
    return forcings_lib.forcings_spec([
        *self.initializer.forcing_reads,
        *self.atmosphere_step.forcing_reads,
        *(r for op in self.operators.values() for r in op.forcing_reads),
    ])

  def _fields(
      self, names: Iterable[str]
  ) -> dict[str, random_fields_lib.RandomField]:
    return {k: self.random_fields[k] for k in names}

  def _samples(
      self, names: Iterable[str], states: random_fields_lib.RandomStates
  ) -> random_fields_lib.Samples:
    """Returns the samples of the named random fields in `states`."""
    return random_fields_lib.random_samples(self._fields(names), states)

  def initial_state(
      self, inputs: dict[str, State], forcings: Forcings, rng: cx.Field
  ) -> ModelState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the initializer.
      forcings: Forcing datasets covering the initial time, read by learned
        components of the initializer.
      rng: Key for the random fields. It is split into one key per random
        field of the model, in their order.

    Returns:
      The initial state. Its diagnostics are zero, since no step has been
      taken.
    """
    random_states = random_fields_lib.initial_random_states(
        self._fields(self._random_field_names), rng
    )
    prognostics = self.initializer(
        inputs,
        forcings,
        self._samples(self.initializer.random_fields, random_states),
    )
    return ModelState(
        prognostics=prognostics,
        random_states={
            k: random_states[k] for k in self._stepped_random_fields
        },
        water_budget=self.atmosphere_step.initial_water_budget_state(),
    )

  def _atmosphere_step(
      self, state: ModelState, forcings: Forcings
  ) -> ModelState:
    step = self.atmosphere_step
    prognostics, water_budget = step(
        state.prognostics,
        state.water_budget,
        forcings_lib.sliced_forcings(
            step.forcing_reads, forcings, state.prognostics['time']
        ),
        self._samples(step.random_fields, state.random_states),
    )
    return ModelState(
        prognostics=prognostics,
        random_states=random_fields_lib.advanced_random_states(
            self._fields(self._stepped_random_fields), state.random_states
        ),
        water_budget=water_budget,
    )

  def step(self, state: ModelState, forcings: Forcings) -> ModelState:
    """Returns `state` advanced by one model timestep.

    Each atmosphere step reads the forcings and the samples of random fields
    at its start, and every random field in the state advances once per
    atmosphere step.

    Args:
      state: State to advance.
      forcings: Forcing datasets covering the timestep.

    Returns:
      The advanced state.
    """

    # The model is passed through nnx transforms rather than closed over,
    # because nnx transforms inside it refuse modules from outer traces.
    def atmosphere_step(model: Model, state: ModelState) -> ModelState:
      return model._atmosphere_step(state, forcings)  # pylint: disable=protected-access

    atmosphere_step = _maybe_remat(
        atmosphere_step, self.remat == 'atmosphere_step'
    )
    aggregate = _maybe_remat(
        _repeat(atmosphere_step, self.timesteps.num_physics_steps),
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
    diagnostics = self.atmosphere_step.diagnostic_values(state.water_budget)
    outputs = {}
    for k, query in queries.items():
      if k in self.operators:
        operator = self.operators[k]
        outputs[k] = operator.observe(
            prognostics,
            forcings_lib.sliced_forcings(
                operator.forcing_reads, forcings, prognostics['time']
            ),
            self._samples(operator.random_fields, state.random_states),
            diagnostics,
            query,
        )
      elif k == DIAGNOSTICS_KEY:
        outputs[k] = operators_lib.observe_fields(diagnostics, query)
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
    diagnostic values of the atmosphere step; query them as
    `'nondim_diagnostics'` unless their names have physical units in
    `units_mapping`. Observing does not change the state.

    Time convention: operators observe the prognostics, a snapshot at the
    state's time T. Diagnostics, and the water budget that constrained
    operators read, are those of the atmosphere step that ended at T, which
    was computed from the prognostics one physics timestep before T. They
    are zero for an initial state.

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


@dataclasses.dataclass
class ModelComponents:
  """Learned and diagnostic components of a model, see `ModelConfig.assemble`.

  Attributes:
    learned_physics: Maps nondimensional prognostics, including `time`, the
      forcing values it reads and samples of random fields to tendencies of
      every other prognostic.
    water_budget: Diagnoses the water budget of every atmosphere step, if
      any.
    tendency_fixers: Adjust the tendencies of every atmosphere step before
      the dynamical core, in order.
    state_fixers: Adjust the state at the end of every atmosphere step, in
      order.
    operators: Observation operators on nondimensional prognostics.
    assimilation_corrections: Learned corrections of assimilation sources,
      keyed by source name.
    random_fields: The random fields whose samples the components read, by
      name.
  """

  learned_physics: components_lib.Component
  water_budget: water_budget_lib.WaterBudget | None
  tendency_fixers: list[fixers_lib.TendencyFixer]
  state_fixers: list[fixers_lib.StateFixer]
  operators: dict[str, operators_lib.Operator]
  assimilation_corrections: dict[str, initializers_lib.AssimilationCorrection]
  random_fields: dict[str, random_fields_lib.RandomField]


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
    feature_groups: Names of features read together, by group name. A
      component that lists a group under its `features.groups` reads every
      feature of the group.
    random_fields: Random fields whose samples learned components read as
      features, by name, see `random_fields`. Components that list the same
      field read the same sample. Each field is sampled when a forecast
      starts; those the atmosphere step or an operator reads advance once per
      atmosphere step.
    water_budget: The water budget diagnosed in every atmosphere step, if
      any.
      Operators that constrain precipitation or evaporation need it.
    tendency_fixers: Fixers adjusting the tendencies of learned physics
      before the dynamical core in every atmosphere step, in the order they
      are applied, see `fixers`. The water budget sees the tendencies before
      them. Each type may be given once.
    state_fixers: Fixers adjusting the state after the dynamical core in
      every atmosphere step, in the order they are applied, see `fixers`.
      Each type may be given once.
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
  feature_groups: dict[str, list[str]] = dataclasses.field(default_factory=dict)
  random_fields: dict[str, random_fields_lib.RandomFieldConfig] = (
      dataclasses.field(default_factory=dict)
  )
  water_budget: water_budget_lib.WaterBudgetConfig | None = None
  tendency_fixers: list[fixers_lib.TendencyFixerSelector] = dataclasses.field(
      default_factory=list
  )
  state_fixers: list[fixers_lib.StateFixerSelector] = dataclasses.field(
      default_factory=list
  )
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
    operators = {k: s.operator for k, s in self.operators.items()}
    observed = []
    if self.water_budget is not None:
      observed = self.water_budget.operator_keys
    keys = [*self.operators, *observed, self.prognostics_data_key]
    _check_operator_keys(keys)
    if duplicates := sorted({k for k in keys if keys.count(k) > 1}):
      raise ValueError(
          f'Operator keys {duplicates} are used more than once, by operators,'
          ' the accumulation observed as an operator or the prognostics'
          ' operator.'
      )
    for name, operator in operators.items():
      if operator.reads_water_budget and self.water_budget is None:
        raise ValueError(
            f'Operator {name!r} constrains the water budget, which needs'
            ' `water_budget` to be configured.'
        )
    if self.water_budget is not None:
      self.water_budget.validate(operators)
    readers = {
        learned_physics_lib.COMPONENT: (
            self.learned_physics.features.random_fields
        )
    }
    readers |= {
        f'Operator {name!r}': operator.random_fields
        for name, operator in operators.items()
    }
    readers |= {
        f'{assimilation_lib.COMPONENT} {name!r}': source.random_fields
        for name, source in self.assimilation_sources.items()
    }
    for reader, names in readers.items():
      random_fields_lib.check_random_fields(reader, names, self.random_fields)
    for group, names in self.feature_groups.items():
      if unknown := [n for n in names if n not in self.features]:
        raise ValueError(
            f'Feature group {group!r} lists features {unknown} that are not'
            f' defined, available: {sorted(self.features)}.'
        )
    # Each raises if the component reads an undefined group, a feature
    # twice or a feature named like its own inputs.
    self.learned_physics.feature_names(self.feature_groups)
    for name, operator in operators.items():
      operator.feature_names(name, self.feature_groups)
    for name, source in self.assimilation_sources.items():
      source.feature_names(name, self.feature_groups)
    self._check_fixers('Tendency fixer', self.tendency_fixers)
    self._check_fixers('State fixer', self.state_fixers)
    summary = model_summary.ModelSummary(
        physics_timestep=self.timesteps.build().physics_timestep,
        tracers=tuple(self.tracers),
        operator_variables={
            k: op.surface_variables for k, op in operators.items()
        },
    )
    for fixer in [*self.tendency_fixers, *self.state_fixers]:
      fixer.check(summary)

  def _check_fixers(
      self,
      kind: str,
      fixers: Sequence[
          fixers_lib.TendencyFixerSelector | fixers_lib.StateFixerSelector
      ],
  ):
    types = [f.type for f in fixers]
    if duplicates := sorted({t for t in types if types.count(t) > 1}):
      raise ValueError(f'{kind}s {duplicates} are given more than once.')
    conserved = set(self.dycore.conserve_global_mean)
    for fixer in fixers:
      if both := sorted(fixer.adjusted_prognostics & conserved):
        raise ValueError(
            f'{kind} {fixer.type!r} adjusts {both}, whose global mean'
            ' dycore.conserve_global_mean holds fixed; use one or the other.'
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
    context = self.build_context(mesh, data, rngs)
    return self.assemble(context, self.build_components(context))

  def build_context(
      self,
      mesh: parallelism.Mesh,
      data: model_data_lib.ModelData,
      rngs: nnx.Rngs,
  ) -> build_context_lib.BuildContext:
    """Builds what the components of the model are built from.

    `build` is `build_context`, `build_components` and `assemble` in turn.
    They are separate so that a model can be assembled from components other
    than the configured ones.

    Args:
      mesh: Mesh for the model grids.
      data: Values derived from data, on the model's grids.
      rngs: Random number generators for parameter initialization.

    Returns:
      The context.
    """
    sim_units = units.get_si_units()
    timesteps = self.timesteps.build()
    grids = self.grids.build(mesh)
    data.check_grid(grids.model.lon_lat_grid)
    return build_context_lib.BuildContext(
        grids=grids,
        orography=self.orography.build(grids, data, sim_units, rngs),
        data=data,
        sim_units=sim_units,
        tracers=self.tracers,
        timesteps=timesteps,
        random_fields={
            k: c.build(grids, timesteps.physics_timestep, sim_units)
            for k, c in self.random_fields.items()
        },
        feature_groups=self.feature_groups,
        rngs=rngs,
    )

  def build_components(
      self, context: build_context_lib.BuildContext
  ) -> ModelComponents:
    """Builds the configured learned and diagnostic components.

    Args:
      context: What the components are built from, see `build_context`.

    Returns:
      The components.
    """
    features = features_lib.build_features(self.features, context)
    operators = {
        k: op.build(k, features, context) for k, op in self.operators.items()
    }
    water_budget = None
    if self.water_budget is not None:
      water_budget = self.water_budget.build(context, operators)
      operators |= self.water_budget.build_observers(water_budget)
    return ModelComponents(
        learned_physics=self.learned_physics.build(features, context),
        water_budget=water_budget,
        tendency_fixers=[
            f.build(context, operators) for f in self.tendency_fixers
        ],
        state_fixers=[f.build(context, operators) for f in self.state_fixers],
        operators=operators,
        assimilation_corrections={
            name: correction
            for name, source in self.assimilation_sources.items()
            if (correction := source.build_correction(features, context))
            is not None
        },
        random_fields=context.random_fields,
    )

  def assemble(
      self,
      context: build_context_lib.BuildContext,
      components: ModelComponents,
  ) -> Model:
    """Builds the model from its components.

    Besides `components`, the model has a dynamical core, an operator
    observing its prognostics and an initializer for each source of initial
    states.

    Args:
      context: What the components are built from, see `build_context`.
      components: Learned and diagnostic components, such as those of
        `build_components`.

    Returns:
      The model.
    """
    grids = context.grids
    tracers = context.tracers
    timesteps = context.timesteps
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
    atmosphere_step = atmosphere_step_lib.AtmosphereStep(
        learned_physics=components.learned_physics,
        dycore=self.dycore.build(
            grids,
            timesteps,
            context.orography.dycore,
            context.sim_units,
            tracers,
        ),
        timestep=timesteps.physics_timestep,
        water_budget=components.water_budget,
        tendency_fixers=components.tendency_fixers,
        state_fixers=components.state_fixers,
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
            template=prognostics_lib.coords(grids, tracers),
            units=context.units,
            mesh=grids.model.mesh,
        ),
        *(
            source.build(
                tracers=tracers,
                grids=grids,
                orography=context.orography.model,
                units=context.units,
                correction=corrections.get(name),
            )
            for name, source in self.assimilation_sources.items()
        ),
    ])
    return Model(
        initializer=initializer,
        atmosphere_step=atmosphere_step,
        operators=operators,
        random_fields=components.random_fields,
        timesteps=timesteps,
        units=context.units,
        mesh=grids.model.mesh,
        remat=self.remat,
    )
