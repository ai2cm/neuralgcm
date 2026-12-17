"""Named values a model passes to its components.

The model owns the state that changes during a run, and passes each component
the values it reads by name: forcings at the current time, samples of random
processes and values of tendency diagnostics (named values, see GLOSSARY.md).

Every component is called directly and holds no state: it reads named values
from its inputs, alongside the prognostics, through `SharedValueFeatures`.

Which values a component can read depends on when it is called. Learned physics
reads forcings and random samples, since it runs before the tendency
diagnostics of its step. The k-th tendency diagnostic additionally reads values
of the diagnostics before it, updated earlier in the same step. Operators and
the initializer's corrections read every named value, and each also reads the
samples of its own random processes. A model checks when built that each component reads
only values available to it, see `check_shared_keys`.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus.terrax_pending import dynamic_io as pending_dynamic_io
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
from terrax.core import data_specs
from terrax.core import module_utils
from terrax.core import transforms
from terrax.core import typing

Forcings = dict[str, dict[str, cx.Field]]


def merge_shared_values(
    shared: dict[str, cx.Field], values: dict[str, cx.Field], source: str
) -> dict[str, cx.Field]:
  """Returns `shared` with `values` of `source` added, raising on overlap."""
  check_disjoint_names(shared, values, source)
  return shared | values


def check_disjoint_names(
    names: Collection[str], new: Collection[str], source: str
) -> None:
  """Raises if a named value in `new` of `source` has a name in `names`."""
  if duplicate := set(names) & set(new):
    raise ValueError(
        f'Named values {sorted(duplicate)} of {source!r} are already shared'
        ' under those names, by a forcing, random process or diagnostic.'
    )


def check_not_prognostics(
    prognostics: Collection[str], named: Collection[str]
) -> None:
  """Raises if a named value has the name of a prognostic.

  A component reads named values and prognostics from the same inputs, so
  one would silently stand in for the other. Called with the prognostics a
  component is given, since their names are not known when a model is built.

  Args:
    prognostics: Names of the prognostics.
    named: Names of the named values passed with them.
  """
  if clash := sorted(set(prognostics) & set(named)):
    raise ValueError(f'Named values {clash} have the names of prognostics.')


def check_shared_keys(
    module: nnx.Module, available: Collection[str], component: str
) -> None:
  """Raises if `module` reads named values not in `available`.

  Args:
    module: Module whose `SharedValueFeatures` submodules read named values.
    available: Names of the values available to `module` when called, besides
      the forcings it declares itself, see `forcing_values`.
    component: Description of `module` used in errors.
  """
  available = set(available) | set(_forcing_declarations([module]))
  for reader in module_utils.retrieve_subclass_modules(
      module, SharedValueFeatures
  ):
    if missing := [k for k in reader.shared_keys if k not in available]:
      raise ValueError(
          f'{component} reads shared values {missing} that are not available'
          f' to it, available: {sorted(available)}.'
      )


def read_names(module: nnx.Module) -> set[str]:
  """Returns names of the named values `module` reads."""
  readers = module_utils.retrieve_subclass_modules(module, SharedValueFeatures)
  return {k for reader in readers for k in reader.shared_keys}


def with_named_values(
    module: nnx.Module, inputs: dict[str, cx.Field], values: dict[str, cx.Field]
) -> dict[str, cx.Field]:
  """Returns `inputs` of `module` with the named values it reads added.

  Only values the module reads are added, so that it does not treat the
  others as variables of its inputs, as an operator that passes through every
  input would.

  Args:
    module: Component called with the result.
    inputs: Inputs of the component, such as the prognostics.
    values: Named values available to the component.
  """
  names = sorted(read_names(module))
  if missing := [k for k in names if k not in values]:
    raise ValueError(
        f'Named values {missing} are read but not given: {sorted(values)}'
    )
  named = {k: values[k] for k in names}
  check_not_prognostics(inputs, named)
  return inputs | named


def check_holds_no_state(module: nnx.Module, component: str) -> None:
  """Raises if `module` holds state.

  A component has no context: nothing sets its dynamic inputs, samples or
  advances its random processes or resets its diagnostics. State it reads
  must be passed to it as named values instead.

  Args:
    module: Component of a model.
    component: Description of `module` used in errors.
  """
  state = nnx.state(
      module, nnx.Any(typing.SimulationVariable, typing.DynamicInput)
  )
  leaves = jax.tree_util.tree_leaves_with_path(
      state, is_leaf=lambda x: isinstance(x, nnx.Variable)
  )
  if paths := sorted(_format_path(path) for path, _ in leaves):
    raise ValueError(
        f'{component} holds state at {paths}, which nothing sets or advances.'
        ' Read forcings with `ForcingValueFeatures`, and random fields and'
        ' diagnostics with `SharedValueFeatures`.'
    )


def _format_path(path) -> str:
  """Returns the module attribute path of a state leaf, e.g. `'a/b'`."""
  return '/'.join(
      str(getattr(k, 'key', getattr(k, 'idx', k)))
      for k in path
      if not isinstance(k, jax.tree_util.GetAttrKey)
  )


def _forcing_declarations(
    modules: Iterable[nnx.Module],
) -> dict[str, ForcingValueFeatures]:
  """Returns the declaration of every forcing variable `modules` read."""
  declarations = {}
  for module in modules:
    for reader in module_utils.retrieve_subclass_modules(
        module, ForcingValueFeatures
    ):
      for name, coord in reader.keys_to_coords.items():
        if name in declarations:
          other = declarations[name]
          if (other.observation_key, other.keys_to_coords[name]) != (
              reader.observation_key,
              coord,
          ):
            raise ValueError(
                f'Forcing {name!r} is read from dataset'
                f' {reader.observation_key!r} on {coord} and from'
                f' {other.observation_key!r} on {other.keys_to_coords[name]}.'
            )
        declarations[name] = reader
  return declarations


def forcing_names(modules: Iterable[nnx.Module]) -> set[str]:
  """Returns names of the forcings `modules` read as named values.

  Raises if two `ForcingValueFeatures` declare a name differently, since a
  name has one value.
  """
  return set(_forcing_declarations(modules))


def forcing_values(
    modules: Iterable[nnx.Module],
    forcings: Forcings,
    time: cx.Field,
) -> dict[str, cx.Field]:
  """Returns the forcings `modules` read as named values, at `time`.

  Args:
    modules: Modules whose `ForcingValueFeatures` submodules declare forcings.
    forcings: Datasets of dynamic inputs covering `time`.
    time: Time to slice the forcings at.

  Returns:
    The most recent values at `time`, by variable name.
  """
  # A reader is sliced once, however many of its variables are read.
  readers = {id(r): r for r in _forcing_declarations(modules).values()}
  values = {}
  for reader in readers.values():
    values |= pending_dynamic_io.sliced_dynamic_inputs(
        forcings, reader.observation_key, reader.keys_to_coords, time
    )
  return values


@final
class SharedValueFeatures(transforms.TransformABC):
  """Returns named values, read from the inputs, as features.

  Replaces `RandomnessFeatures` of a random process and
  `DiagnosticValueFeatures` of a diagnostic, which read state held in a
  module. A model checks when built that the values are passed to the
  component, see `check_shared_keys`.
  """

  def __init__(self, keys: Sequence[str]):
    self.keys = tuple(keys)

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    if missing := [k for k in self.keys if k not in inputs]:
      raise ValueError(
          f'Named values {missing} not found in inputs {sorted(inputs)}, they'
          ' are only passed when called by a model.'
      )
    return {k: inputs[k] for k in self.keys}

  @property
  def shared_keys(self) -> tuple[str, ...]:
    """Names of the values read."""
    return self.keys


@final
class ForcingValueFeatures(transforms.TransformABC):
  """Returns forcing variables at the time of the inputs, as named values.

  Replaces `terrax.core.feature_transforms.DynamicInputFeatures`. The model
  slices the forcings at the time of the state a component is called with,
  see `forcing_values`, and this transform reads the result by name.
  """

  def __init__(
      self,
      *,
      observation_key: str,
      keys_to_coords: Mapping[str, cx.Coordinate],
  ):
    """Initializes the transform.

    Args:
      observation_key: Key of the dataset of forcings read.
      keys_to_coords: Coordinates of the variables read, without the
        `timedelta` axis of the dataset.
    """
    self.observation_key = observation_key
    self.keys_to_coords = dict(keys_to_coords)
    self.values = SharedValueFeatures(sorted(keys_to_coords))

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    return self.values(inputs)

  @property
  def named_shapes(self) -> dict[str, cx.Field]:
    """Shapes of the forcing variables read, by name."""
    return {k: cx.shape_struct_field(c) for k, c in self.keys_to_coords.items()}

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    """Specification of the forcings read, by dataset."""
    return pending_dynamic_io.dynamic_inputs_spec(
        self.observation_key, self.keys_to_coords
    )


@final
class ConstrainWaterBudget(transforms.TransformABC):
  """Constrains precipitation or evaporation by precipitation + evaporation.

  Equivalent to `terrax.atmosphere.transforms.ConstrainWaterBudget`, reading
  precipitation plus evaporation from its inputs rather than from a
  diagnostic module, and removing it from the outputs. The constrained
  variable is limited to its sign (precipitation positive, evaporation
  negative) and to the budget, and the other variable is diagnosed as the
  remainder of the budget.
  """

  def __init__(
      self,
      *,
      var_to_constrain: str,
      precipitation_key: str,
      evaporation_key: str,
      p_plus_e_key: str,
  ):
    if var_to_constrain not in (precipitation_key, evaporation_key):
      raise ValueError(
          f'{var_to_constrain=} should be either {precipitation_key=} or'
          f' {evaporation_key=}.'
      )
    self.var_to_constrain = var_to_constrain
    self.precipitation_key = precipitation_key
    self.evaporation_key = evaporation_key
    self.p_plus_e_key = p_plus_e_key

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    for key in (self.p_plus_e_key, self.var_to_constrain):
      if key not in inputs:
        raise ValueError(f'{key} not in {inputs.keys()=}')
    p_plus_e = inputs[self.p_plus_e_key]
    observation = inputs[self.var_to_constrain]
    if self.var_to_constrain == self.precipitation_key:
      diagnosed_key = self.evaporation_key
      bound = lambda x, a, b: jnp.maximum(x, jnp.maximum(a, b))
    else:
      diagnosed_key = self.precipitation_key
      bound = lambda x, a, b: jnp.minimum(x, jnp.minimum(a, b))
    constrained = cx.cmap(bound)(observation, p_plus_e, 0)
    outputs = {k: v for k, v in inputs.items() if k != self.p_plus_e_key}
    return outputs | {
        self.var_to_constrain: constrained,
        diagnosed_key: p_plus_e - constrained,
    }


@final
class SharedRandomProcess(nnx.Module):
  """A random process whose sample on `coord` is a named value.

  Replaces a `RandomnessFeatures` instance, whose state a terrax model holds
  in the module. Here the caller holds the state, advances it once per
  physics step and passes the sample to the components that read it.
  """

  def __init__(
      self,
      process: pending_random_processes.FunctionalVectorizedGaussianRandomField,
      coord: cx.Coordinate,
  ):
    check_holds_no_state(process, 'Random process')
    self.process = process
    self.coord = coord

  def initial_state(
      self, rng: cx.Field
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns the state of an unconditional sample from `rng`."""
    return self.process.initial_state(rng)

  def advanced_state(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns `state` advanced by one step of the process."""
    return self.process.advanced_state(state)

  def value(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> cx.Field:
    """Returns the sample of `state` on `coord`."""
    return self.process.values_of_state(state, self.coord)

  def sample_shape(self) -> cx.Field:
    """Returns the shape of samples, as a `jax.ShapeDtypeStruct` field."""
    return jax.eval_shape(
        lambda key: self.value(self.initial_state(cx.field(key))),
        jax.random.key(0),
    )


def initial_random_states(
    processes: Mapping[str, SharedRandomProcess], rng: cx.Field | None
) -> dict[str, pending_random_processes.VectorizedRandomFieldState]:
  """Returns the states of unconditional samples of `processes`.

  Args:
    processes: Random processes of one component, by name.
    rng: Key split across the processes in order, as
      `terrax.core.api.Model.initialize_random_processes` does. May be None
      if there are none.
  """
  if not processes:
    return {}
  if rng is None:
    raise ValueError(
        f'Random processes {sorted(processes)} need an rng to initialize them.'
    )
  n = len(processes)
  keys = cx.cmap(lambda k: tuple(jax.random.split(k, n)))(rng)
  return {
      name: process.initial_state(key)
      for (name, process), key in zip(processes.items(), keys)
  }
