"""A model coupling any number of named component models.

Each component is a model in its own right, such as an atmosphere or an ocean.
A coupling supplies one of the forcing datasets of a target component with
observations of a source component, in place of data:

```
components = {'atmosphere': atmosphere, 'ocean': ocean}
couplings = [
    Coupling('atmosphere', 'ocean', key='atmosphere:surface'),
    Coupling('ocean', 'atmosphere', key='ocean:surface'),
]
model = CoupledModel(components, couplings)
```

Here the ocean reads its forcing dataset `atmosphere:surface` from
observations of the atmosphere, and the atmosphere reads `ocean:surface` from
observations of the ocean. Forcing datasets that no coupling supplies are
read from the forcings given to the coupled model, as for a single model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import graphlib
from typing import Any, final

import coordax as cx
from flax import nnx
import jax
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

  Parameters:
    source: Name of the component that is observed.
    target: Name of the component whose forcing dataset is supplied.
    key: Data key of the forcing dataset of the target.
    source_key: Data key of the observations of the source. Defaults to `key`.
  """

  source: str
  target: str
  key: str
  source_key: str | None = None

  def __post_init__(self):
    if self.source == self.target:
      raise ValueError(
          f'Coupling of {self.key!r} has component {self.source!r} as both'
          ' its source and its target.'
      )

  @property
  def observed_key(self) -> str:
    """Data key of the observations of the source."""
    return self.source_key or self.key


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CoupledState:
  """Complete state of a `CoupledModel`.

  Attributes:
    components: State of each component, by name.
    couplings: Latest observation of each coupling, in the order of the
      model's couplings.
  """

  components: dict[str, Any]
  couplings: tuple[dict[str, cx.Field], ...]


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
  spec = components[coupling.target].forcings_spec[coupling.key]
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
          f' {coupling.key}/{name} on: {e}.'
      ) from e
  return {coupling.observed_key: query}


def _initialization_order(
    components: Mapping[str, model_api.ModelABC], couplings: Sequence[Coupling]
) -> tuple[str, ...]:
  """Returns the names of `components` in the order they are initialized.

  A component whose `initial_state` reads a coupled forcing dataset is
  initialized after the source of that coupling. Components are otherwise
  initialized in the order they are listed.
  """
  sorter = graphlib.TopologicalSorter({name: () for name in components})
  for coupling in couplings:
    if coupling.key in components[coupling.target].initial_forcings_spec:
      sorter.add(coupling.target, coupling.source)
  try:
    return tuple(sorter.static_order())
  except graphlib.CycleError as e:
    raise ValueError(
        'Components cannot be initialized in any order: each of'
        f' {e.args[1]} reads a coupled forcing when it is initialized that'
        ' needs the next one to be initialized.'
    ) from e


@final
class CoupledModel(model_api.ModelABC[CoupledState]):
  """Named component models, stepped in turn and coupled by observations.

  `step` steps the components in the order they are listed, each by the
  timestep they share. The observations of a coupling are refreshed as soon
  as its source has stepped. A target listed after the source of a coupling
  therefore steps with observations of the source at the end of the step, and
  one listed before it with observations at the start of the step.

  `initial_state` initializes components in the order they are listed, except
  that a component whose initialization reads a coupled forcing dataset comes
  after the source of that coupling. A coupling is first observed once its
  source is initialized, with the coupled forcings of the source observed by
  then.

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
        dataset, or no order of initialization satisfies the couplings.
    """
    if not components:
      raise ValueError('A coupled model needs at least one component.')
    timesteps = {name: c.timestep for name, c in components.items()}
    if len(set(timesteps.values())) > 1:
      raise ValueError(f'Components must share one timestep, got {timesteps}.')
    owners: dict[str, str] = {}
    for name, component in components.items():
      for key in component.observation_keys:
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
              f'Coupling of {coupling.key!r} names component {name!r}, which'
              f' is not one of {list(components)}.'
          )
      if coupling.key not in components[coupling.target].forcings_spec:
        raise ValueError(
            f'Component {coupling.target!r} reads no forcing dataset'
            f' {coupling.key!r}.'
        )
      if owners.get(coupling.observed_key) != coupling.source:
        raise ValueError(
            f'Component {coupling.source!r} does not observe'
            f' {coupling.observed_key!r}.'
        )
      if (coupling.target, coupling.key) in supplied:
        raise ValueError(
            f'Several couplings supply {coupling.key!r} of component'
            f' {coupling.target!r}.'
        )
      supplied.add((coupling.target, coupling.key))
    self.components = nnx.data(dict(components))
    self.couplings = tuple(couplings)
    self._queries = tuple(_queries(c, components) for c in couplings)
    self._owners = owners
    self._initialization_order = _initialization_order(components, couplings)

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
    coupled = {c.key for c in self.couplings if c.target == name}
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
  def observation_keys(self) -> frozenset[str]:
    return frozenset(self._owners)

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
      observations: Latest observations of couplings, by their index.
    """
    forcings = dict(forcings)
    for index, coupling in enumerate(self.couplings):
      if coupling.target != name:
        continue
      # Data is not read in place of a coupling that is yet to be observed.
      forcings.pop(coupling.key, None)
      if index in observations:
        # A dataset with one time, which is read at any time of the target.
        # coordax annotates `field` for arrays only, but takes a datetime.
        epoch = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
        forcings[coupling.key] = {
            k: f.broadcast_like(cx.coords.compose(_SNAPSHOT, f.coordinate))
            for k, f in (observations[index] | {'time': epoch}).items()
        }
    return forcings

  def _observe_couplings(
      self,
      name: str,
      state: Any,
      forcings: Datasets,
      observations: Mapping[int, dict[str, cx.Field]],
  ) -> dict[int, dict[str, cx.Field]]:
    """Returns `observations` with those of the couplings from `name` updated.

    Args:
      name: Name of the source component.
      state: State of the component.
      forcings: Forcings given to the coupled model.
      observations: Latest observations of couplings, by their index.
    """
    observations = dict(observations)
    component_forcings = self._forcings(name, forcings, observations)
    for index, coupling in enumerate(self.couplings):
      if coupling.source == name:
        observed = self.components[name].observe(
            state, self._queries[index], component_forcings
        )
        observations[index] = dict(observed[coupling.observed_key])
    return observations

  def initial_state(
      self, inputs: Datasets, forcings: Datasets, rng: cx.Field
  ) -> CoupledState:
    """Returns the initial state.

    Args:
      inputs: Input datasets read by the components.
      forcings: Forcings at the initial time that no coupling supplies.
      rng: Key for random processes, split into a key for each component in
        the order they are listed.
    """
    count = len(self.components)
    keys = cx.cmap(lambda key: tuple(jax.random.split(key, count)))(rng)
    rngs = dict(zip(self.components, keys))
    states = {}
    observations: dict[int, dict[str, cx.Field]] = {}
    for name in self._initialization_order:
      states[name] = self.components[name].initial_state(
          inputs, self._forcings(name, forcings, observations), rngs[name]
      )
      observations = self._observe_couplings(
          name, states[name], forcings, observations
      )
    return CoupledState(
        {name: states[name] for name in self.components},
        tuple(observations[i] for i in range(len(self.couplings))),
    )

  def step(self, state: CoupledState, forcings: Datasets) -> CoupledState:
    """Returns `state` with every component advanced by one timestep.

    Args:
      state: State to advance.
      forcings: Forcings covering the timestep that no coupling supplies.
    """
    states = dict(state.components)
    observations = dict(enumerate(state.couplings))
    for name, component in self.components.items():
      states[name] = component.step(
          states[name], self._forcings(name, forcings, observations)
      )
      observations = self._observe_couplings(
          name, states[name], forcings, observations
      )
    return CoupledState(
        states, tuple(observations[i] for i in range(len(self.couplings)))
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
    observations = dict(enumerate(state.couplings))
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

    Observations of couplings are sharded by the 'horizontal' schema of
    `mesh`, like observations that are evaluated.
    """
    return CoupledState(
        {
            name: component.shard_state(state.components[name], mesh)
            for name, component in self.components.items()
        },
        mesh.with_sharding_constraint(state.couplings, 'horizontal'),
    )
