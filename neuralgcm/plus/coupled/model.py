"""A model coupling any number of named component models.

Each component is a model in its own right, such as an atmosphere or an ocean.
A coupling supplies one of the forcing datasets of a target component with
observations of a source component, in place of data:

```
components = {'atmosphere': atmosphere, 'ocean': ocean}
couplings = [
    Coupling('atmosphere', 'ocean', data_key='atmosphere:surface'),
    Coupling('ocean', 'atmosphere', data_key='ocean:surface'),
]
model = CoupledModel(components, couplings)
```

Here the ocean reads its forcing dataset `atmosphere:surface` from
observations of the atmosphere, and the atmosphere reads `ocean:surface` from
observations of the ocean. Forcing datasets that no coupling supplies are
read from the forcings given to the coupled model, as for a single model.

A coupling supplies the latest observation of its source, or with a
`mean_interval` the mean of the observations over each such interval, as
suits a flux that the target is to receive the total of.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.base import operator_utils
from neuralgcm.plus import model_api
import numpy as np
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import typing

Datasets = model_api.Datasets
# The time axis of a coupled forcing dataset, which has one time.
_SNAPSHOT = coordinates.TimeDelta(np.zeros(1, 'timedelta64[s]'))


@dataclasses.dataclass(frozen=True)
class Coupling:
  """Supplies a forcing dataset of one component by observing another.

  The source is observed on the coordinates the target reads the dataset on,
  in the units of the dataset, once the source is initialized and after each
  of its steps. The target reads the latest observation whatever its own
  time.

  With a `mean_interval`, the target instead reads the mean of the
  observations taken after each step of the source in the latest whole
  interval, counted from the initial time. Until the first interval is whole
  it reads the observation of the initial state. The observations must be of
  floating point numbers.

  Parameters:
    source: Name of the component that is observed.
    target: Name of the component whose forcing dataset is supplied.
    data_key: Data key of the forcing dataset of the target.
    source_data_key: Data key of the observations of the source. Defaults to
      `data_key`.
    mean_interval: Interval that observations are averaged over, a multiple
      of the timestep of the coupled model. By default the target reads the
      latest observation.
  """

  source: str
  target: str
  data_key: str
  source_data_key: str | None = None
  mean_interval: np.timedelta64 | None = None

  def __post_init__(self):
    if self.mean_interval is not None and self.mean_interval <= np.timedelta64(
        0, 's'
    ):
      raise ValueError(
          f'Coupling of {self.data_key!r} has a mean_interval of'
          f' {self.mean_interval}, which must be positive.'
      )
    if self.source == self.target:
      raise ValueError(
          f'Coupling of {self.data_key!r} has component {self.source!r} as'
          ' both its source and its target.'
      )

  @property
  def observed_data_key(self) -> str:
    """Data key of the observations of the source."""
    return (
        self.data_key if self.source_data_key is None else self.source_data_key
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CoupledState:
  """Complete state of a `CoupledModel`.

  Attributes:
    components: State of each component, by name.
    coupled_forcings: The forcing variables that each coupling supplies to
      its target, in the order of the model's couplings: the latest
      observation of the source, or the mean of its observations over the
      latest whole `mean_interval`, before the first of which it is the
      observation of the initial state.
    sums: Sum of the observations of each coupling in its `mean_interval` so
      far, in the order of the model's couplings. Empty for a coupling
      without one.
    steps: Number of steps taken since the initial state.
  """

  components: dict[str, Any]
  coupled_forcings: tuple[dict[str, cx.Field], ...]
  sums: tuple[dict[str, cx.Field], ...]
  steps: cx.Field


def _snapshot_coordinate(spec: object) -> cx.Coordinate:
  """Returns the coordinate of one time of a forcing variable of spec `spec`.

  Raises:
    ValueError: If `spec` leaves an axis other than time to be set by data.
  """
  spec, _ = data_specs.unwrap_optional(spec)
  # Forcing specs are terrax's union of a coordinate and a `CoordSpec`, which
  # terrax finalizes with the coordinate of data. A coupling has no data, so
  # the coordinate of the spec is used, which needs it to be exact.
  if isinstance(spec, data_specs.CoordSpec):
    inexact = {
        dim: rule
        for dim, rule in spec.dim_match_rules.items()
        if dim != _SNAPSHOT.dims[0] and rule != data_specs.AxisMatchRules.EXACT
    }
    if inexact:
      raise ValueError(f'axes {sorted(inexact)} are set by data')
    spec = spec.coord
  if not isinstance(spec, cx.Coordinate):
    raise ValueError(f'{spec} is not a coordinate')
  return cx.coords.compose(
      *(axis for axis in spec.axes if axis.dims != _SNAPSHOT.dims)
  )


def _queries(
    coupling: Coupling, components: Mapping[str, model_api.ModelABC]
) -> typing.Queries:
  """Returns the queries of the source that supply the target's dataset."""
  spec = components[coupling.target].forcings_spec[coupling.data_key]
  query = {}
  for name, variable_spec in spec.items():
    if name == 'time':
      continue
    try:
      query[name] = _snapshot_coordinate(variable_spec)
    except ValueError as e:
      raise ValueError(
          f'Component {coupling.source!r} cannot be observed on the'
          f' coordinate that {coupling.target!r} reads'
          f' {coupling.data_key}/{name} on: {e}.'
      ) from e
  return {coupling.observed_data_key: query}


@dataclasses.dataclass(frozen=True)
class _InitializationRound:
  """Components to initialize, then couplings to observe for the first time.

  Attributes:
    components: Names of the components, in the order they are initialized.
    couplings: Indices of the couplings, in the order they are observed.
  """

  components: tuple[str, ...]
  couplings: tuple[int, ...]


def _initialization_rounds(
    components: Mapping[str, model_api.ModelABC], couplings: Sequence[Coupling]
) -> tuple[_InitializationRound, ...]:
  """Returns the rounds that initialize `components` and observe `couplings`.

  A component is initialized once every coupling that supplies a forcing
  dataset its `initial_state` reads is observed. A coupling is observed once
  its source is initialized and every coupling that supplies a forcing
  dataset the observation reads is observed. Each round takes all that are
  ready, in the order they are listed.

  Raises:
    ValueError: If components or couplings are left that wait on each other.
  """
  supplying = {(c.target, c.data_key): i for i, c in enumerate(couplings)}

  def needed(name: str, spec: Mapping[str, Any]) -> set[int]:
    """Indices of the couplings that supply datasets of `spec` to `name`."""
    return {supplying[name, k] for k in spec if (name, k) in supplying}

  initialized: set[str] = set()
  observed: set[int] = set()
  rounds = []
  while len(initialized) < len(components) or len(observed) < len(couplings):
    names = tuple(
        name
        for name, component in components.items()
        if name not in initialized
        and needed(name, component.initial_forcings_spec) <= observed
    )
    initialized.update(names)
    indices = tuple(
        i
        for i, c in enumerate(couplings)
        if i not in observed
        and c.source in initialized
        and needed(
            c.source,
            components[c.source].observation_forcings_spec[c.observed_data_key],
        )
        <= observed
    )
    observed.update(indices)
    if not names and not indices:
      waiting = [name for name in components if name not in initialized]
      unobserved = [
          f'{c.data_key!r} of {c.target!r} from {c.source!r}'
          for i, c in enumerate(couplings)
          if i not in observed
      ]
      raise ValueError(
          f'Components {waiting} cannot be initialized and couplings'
          f' {unobserved} cannot be observed for the first time: each reads a'
          ' coupled forcing dataset that is supplied only after it.'
      )
    rounds.append(_InitializationRound(names, indices))
  return tuple(rounds)


@final
class CoupledModel(model_api.ModelABC[CoupledState]):
  """Named component models, stepped in turn and coupled by observations.

  `step` steps the components in the order they are listed, each by the
  timestep they share. A coupling is observed as soon as its source has
  stepped. A target listed after the source of a coupling therefore steps
  with observations of the source at the end of the step, and one listed
  before it with observations at the start of the step. A coupling with a
  `mean_interval` changes what its target reads only on the steps that
  complete an interval.

  `initial_state` initializes a component once the coupled forcing datasets
  that its initialization reads are observed, and first observes a coupling
  once its source is initialized and the coupled forcing datasets that the
  observation reads are observed. Components and couplings that are ready
  together are taken in the order they are listed.

  Queries of `observe` go to the component that observes their data key.
  """

  def __init__(
      self,
      components: Mapping[str, model_api.ModelABC],
      couplings: Sequence[Coupling] = (),
  ):
    """Initializes the model.

    Args:
      components: Component models by name, in the order they are stepped.
      couplings: Couplings between components.

    Raises:
      ValueError: If there are no components, components differ in timestep
        or observe the same data key, a coupling names a missing component,
        forcing dataset or observation, two couplings supply the same forcing
        dataset, a `mean_interval` is not a multiple of the timestep, or
        components cannot be initialized and couplings first
        observed in any order, as each waits on another.
    """
    if not components:
      raise ValueError('A coupled model needs at least one component.')
    timesteps = {name: c.timestep for name, c in components.items()}
    if len(set(timesteps.values())) > 1:
      raise ValueError(f'Components must share one timestep, got {timesteps}.')
    owners: dict[str, str] = {}
    for name, component in components.items():
      for key in component.observation_forcings_spec:
        if key in owners:
          raise ValueError(
              f'Components {owners[key]!r} and {name!r} both observe {key!r}.'
          )
        owners[key] = name
    supplied = set()
    for coupling in couplings:
      for name in (coupling.source, coupling.target):
        if name not in components:
          raise ValueError(
              f'Coupling of {coupling.data_key!r} names component {name!r},'
              f' which is not one of {list(components)}.'
          )
      if coupling.data_key not in components[coupling.target].forcings_spec:
        raise ValueError(
            f'Component {coupling.target!r} reads no forcing dataset'
            f' {coupling.data_key!r}.'
        )
      if owners.get(coupling.observed_data_key) != coupling.source:
        raise ValueError(
            f'Component {coupling.source!r} does not observe'
            f' {coupling.observed_data_key!r}.'
        )
      if (coupling.target, coupling.data_key) in supplied:
        raise ValueError(
            f'Several couplings supply {coupling.data_key!r} of component'
            f' {coupling.target!r}.'
        )
      supplied.add((coupling.target, coupling.data_key))
    timestep = next(iter(timesteps.values()))
    interval_steps: list[int | None] = []
    for coupling in couplings:
      interval = coupling.mean_interval
      if interval is not None and interval % timestep != np.timedelta64(0, 's'):
        raise ValueError(
            f'Coupling of {coupling.data_key!r} has a mean_interval of'
            f' {interval}, which is not a multiple of the timestep {timestep}.'
        )
      interval_steps.append(
          None if interval is None else int(interval / timestep)
      )
    self.components = nnx.data(dict(components))
    self.couplings = tuple(couplings)
    self._coupling_queries = tuple(_queries(c, components) for c in couplings)
    self._owners = owners
    # Steps in the `mean_interval` of each coupling, None if it has none.
    self._interval_steps = tuple(interval_steps)
    self._initialization_rounds = _initialization_rounds(components, couplings)

  @property
  def timestep(self) -> np.timedelta64:
    return next(iter(self.components.values())).timestep

  @property
  def inputs_spec(self) -> model_api.Specs:
    """Specs of the inputs that the components' `initial_state` read."""
    return operator_utils.merge_inputs_specs(
        *(c.inputs_spec for c in self.components.values())
    )

  def _uncoupled(self, name: str, spec: model_api.Specs) -> model_api.Specs:
    """Returns the datasets of `spec` that no coupling supplies to `name`."""
    coupled = {c.data_key for c in self.couplings if c.target == name}
    return {key: value for key, value in spec.items() if key not in coupled}

  @property
  def forcings_spec(self) -> model_api.Specs:
    """Specs of the forcings that components read and no coupling supplies."""
    return operator_utils.merge_inputs_specs(*(
        self._uncoupled(name, c.forcings_spec)
        for name, c in self.components.items()
    ))

  @property
  def initial_forcings_spec(self) -> model_api.Specs:
    return operator_utils.merge_inputs_specs(*(
        self._uncoupled(name, c.initial_forcings_spec)
        for name, c in self.components.items()
    ))

  @property
  def observation_forcings_spec(self) -> dict[str, model_api.Specs]:
    return {
        key: self._uncoupled(
            name, self.components[name].observation_forcings_spec[key]
        )
        for key, name in self._owners.items()
    }

  def _forcings(
      self,
      name: str,
      forcings: Datasets,
      observations: Mapping[int, dict[str, cx.Field]],
  ) -> Datasets:
    """Returns the forcings of component `name`.

    Args:
      name: Name of the component.
      forcings: Forcings given to the coupled model.
      observations: What the target of each coupling reads, by its index.
    """
    forcings = dict(forcings)
    for index, coupling in enumerate(self.couplings):
      if coupling.target != name:
        continue
      # Data is not read in place of a coupling that is yet to be observed.
      forcings.pop(coupling.data_key, None)
      if index in observations:
        # A dataset with one time, which is read at any time of the target.
        # coordax annotates `field` for arrays only, but takes a datetime.
        epoch = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
        forcings[coupling.data_key] = {
            k: f.broadcast_like(cx.coords.compose(_SNAPSHOT, f.coordinate))
            for k, f in (observations[index] | {'time': epoch}).items()
        }
    return forcings

  def _observe_coupling(
      self,
      index: int,
      state: Any,
      forcings: Datasets,
      observations: Mapping[int, dict[str, cx.Field]],
  ) -> dict[str, cx.Field]:
    """Returns the observation of the coupling of index `index`.

    Args:
      index: Index of the coupling.
      state: State of the source of the coupling.
      forcings: Forcings given to the coupled model.
      observations: What the target of each coupling reads, by its index.
    """
    coupling = self.couplings[index]
    observed = self.components[coupling.source].observe(
        state,
        self._coupling_queries[index],
        self._forcings(coupling.source, forcings, observations),
    )
    return dict(observed[coupling.observed_data_key])

  def _accumulate(
      self,
      index: int,
      observation: dict[str, cx.Field],
      value: dict[str, cx.Field],
      total: dict[str, cx.Field],
      steps: cx.Field,
  ) -> tuple[dict[str, cx.Field], dict[str, cx.Field]]:
    """Returns what the target of a coupling reads and the sum of its interval.

    Args:
      index: Index of the coupling.
      observation: Observation of the source after its latest step.
      value: What the target read before that step.
      total: Sum of the earlier observations in the interval.
      steps: Number of steps taken, counting the latest.
    """
    interval_steps = self._interval_steps[index]
    if interval_steps is None:
      return observation, total
    # Whether the latest step completes an interval.
    whole = cx.cmap(lambda n: n % interval_steps == 0)(steps)
    where = cx.cmap(jnp.where)
    new_value, new_total = {}, {}
    for name, field in observation.items():
      summed = total[name] + field
      new_value[name] = where(whole, summed / interval_steps, value[name])
      new_total[name] = where(whole, cx.cmap(jnp.zeros_like)(summed), summed)
    return new_value, new_total

  def initial_state(
      self, inputs: Datasets, forcings: Datasets, rng: cx.Field
  ) -> CoupledState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the components.
      forcings: Forcings at the initial time that no coupling supplies.
      rng: Key for random processes, split into a key for each component in
        the order they are listed.

    Raises:
      ValueError: If a coupling with a `mean_interval` observes a field that
        is not of floating point numbers.
    """
    count = len(self.components)
    keys = cx.cmap(lambda key: tuple(jax.random.split(key, count)))(rng)
    rngs = dict(zip(self.components, keys))
    states = {}
    observations: dict[int, dict[str, cx.Field]] = {}
    for round_ in self._initialization_rounds:
      for name in round_.components:
        states[name] = self.components[name].initial_state(
            inputs, self._forcings(name, forcings, observations), rngs[name]
        )
      for index in round_.couplings:
        observations[index] = self._observe_coupling(
            index, states[self.couplings[index].source], forcings, observations
        )
    values = tuple(observations[i] for i in range(len(self.couplings)))
    for coupling, value in zip(self.couplings, values):
      # A mean of integers is not of their dtype, which a state must keep.
      for name, field in value.items():
        dtype = jnp.result_type(field.data)
        if coupling.mean_interval is not None and not jnp.issubdtype(
            dtype, jnp.floating
        ):
          raise ValueError(
              f'Coupling of {coupling.data_key!r} has a mean_interval and'
              f' observes {name!r} of dtype {dtype}, which must be floating.'
          )
    sums = tuple(
        {}
        if interval_steps is None
        else {k: cx.cmap(jnp.zeros_like)(f) for k, f in value.items()}
        for value, interval_steps in zip(values, self._interval_steps)
    )
    return CoupledState(
        {name: states[name] for name in self.components},
        values,
        sums,
        cx.field(jnp.zeros((), jnp.int32)),
    )

  def step(self, state: CoupledState, forcings: Datasets) -> CoupledState:
    """Returns `state` with every component advanced by one timestep.

    Args:
      state: State to advance.
      forcings: Forcings covering the timestep that no coupling supplies.
    """
    states = dict(state.components)
    values = dict(enumerate(state.coupled_forcings))
    sums = dict(enumerate(state.sums))
    steps = state.steps + 1
    for name, component in self.components.items():
      states[name] = component.step(
          states[name], self._forcings(name, forcings, values)
      )
      # Each is observed with the couplings as they were when the source
      # had stepped, so their order does not matter.
      observed = {
          index: self._observe_coupling(index, states[name], forcings, values)
          for index, coupling in enumerate(self.couplings)
          if coupling.source == name
      }
      for index, observation in observed.items():
        values[index], sums[index] = self._accumulate(
            index, observation, values[index], sums[index], steps
        )
    count = range(len(self.couplings))
    return CoupledState(
        states,
        tuple(values[i] for i in count),
        tuple(sums[i] for i in count),
        steps,
    )

  def observe(
      self, state: CoupledState, queries: typing.Queries, forcings: Datasets
  ) -> typing.Observation:
    """Returns observations of the components that observe `queries`.

    Args:
      state: State to observe.
      queries: Queries by data key, each observed by one component.
      forcings: Forcings at the time of `state` that no coupling supplies.

    Raises:
      ValueError: If no component observes the data key of a query.
    """
    if unknown := sorted(set(queries) - set(self._owners)):
      raise ValueError(
          f'No component observes {unknown}; components observe'
          f' {sorted(self._owners)}.'
      )
    observations = dict(enumerate(state.coupled_forcings))
    observed = {}
    for name, component in self.components.items():
      component_queries = {
          key: query
          for key, query in queries.items()
          if self._owners[key] == name
      }
      if component_queries:
        observed |= component.observe(
            state.components[name],
            component_queries,
            self._forcings(name, forcings, observations),
        )
    return {key: observed[key] for key in queries}

  def shard_state(
      self, state: CoupledState, mesh: parallelism.Mesh
  ) -> CoupledState:
    """Returns `state` with each component's state sharded by `mesh`.

    Observations of couplings and their sums are sharded by the 'horizontal'
    schema of `mesh`, like observations that are evaluated.
    """
    return CoupledState(
        {
            name: component.shard_state(state.components[name], mesh)
            for name, component in self.components.items()
        },
        mesh.with_sharding_constraint(state.coupled_forcings, 'horizontal'),
        mesh.with_sharding_constraint(state.sums, 'horizontal'),
        state.steps,
    )
