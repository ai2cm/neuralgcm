"""Learned components and the features they read.

A learned component, such as learned physics or the network of an
observation operator, is called with three arguments: its inputs, such as
the prognostics, and two *side inputs* that its caller prepares for it:

- the values of the forcings it declares (`forcing_reads`), sliced at the
  time of its inputs;
- samples of the random fields it declares (`random_fields`), by name.

Components hold weights and no simulation state, so the same call with the
same arguments gives the same result.

A component reads the model features and random fields its config lists (see
`ComponentFeaturesConfig`), and features of its own inputs, such as the
prognostics, which it builds itself.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
from typing import Protocol, cast, final

import coordax as cx
from flax import nnx
from neuralgcm.plus import build_context
from neuralgcm.plus import column_networks
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import networks
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from terrax.core import learned_transforms
from terrax.core import parallelism
from terrax.core import towers
from terrax.core import transforms
from terrax.core import typing

State = prognostics_lib.State
ForcingValues = forcings_lib.ForcingValues
Samples = random_fields_lib.Samples


class Component(Protocol):
  """A learned component: maps its inputs and side inputs to fields."""

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables read."""
    ...

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples are read."""
    ...

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples, /
  ) -> State:
    """Returns the outputs of the component.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of `random_fields`, by name.
    """
    ...


def as_transform(fn: Callable[[State], State]) -> typing.Transform:
  """Returns `fn` typed as a terrax transform that is only ever called.

  terrax modules take transforms of one dictionary of fields. To give such a
  module a component, the side inputs of one call are bound to it in a
  function. A function lacks the `output_shapes` of terrax's `Transform`
  protocol, so this is only for modules that call the transform and do
  nothing else with it.
  """
  return cast(typing.Transform, fn)


def _duplicates(names: Sequence[str]) -> list[str]:
  return sorted({n for n in names if names.count(n) > 1})


def _check_reserved(
    component: str, names: Sequence[str], reserved: Collection[str]
) -> None:
  if used := sorted(set(names) & set(reserved)):
    raise ValueError(
        f'{component} feature names {used} are reserved for its own inputs.'
    )


@dataclasses.dataclass
class ComponentFeaturesConfig:
  """The features a learned component reads besides its own inputs.

  Parameters:
    groups: Names of the model's `feature_groups` read. A group stands for
      the features it lists, so components that read the same features need
      not each list them.
    names: Names of the model's `features` read besides those of `groups`.
    random_fields: Names of the model's `random_fields` whose samples are
      read as features.
    input_clip: Normalized features are clipped smoothly to this magnitude.
  """

  groups: list[str] = dataclasses.field(default_factory=list)
  names: list[str] = dataclasses.field(default_factory=list)
  random_fields: list[str] = dataclasses.field(default_factory=list)
  input_clip: float = features_lib.DEFAULT_INPUT_CLIP

  def __post_init__(self):
    networks.check_positive(input_clip=self.input_clip)
    if duplicates := _duplicates(self.groups):
      raise ValueError(f'A component reads feature groups {duplicates} twice.')
    if duplicates := _duplicates([*self.names, *self.random_fields]):
      raise ValueError(f'A component reads features {duplicates} twice.')

  def feature_names(
      self,
      component: str,
      feature_groups: Mapping[str, Sequence[str]],
      reserved: Collection[str],
  ) -> list[str]:
    """Names of the model features read: those of `groups`, then `names`.

    Args:
      component: Name of the component, for error messages.
      feature_groups: Names of the features of each of the model's feature
        groups.
      reserved: Names of the features of the component's own inputs.

    Raises:
      ValueError: If a group is not one of `feature_groups`, a feature is
        read twice, through two groups or a group and `names`, or a feature
        of a group has a reserved name.
    """
    if unknown := [g for g in self.groups if g not in feature_groups]:
      raise ValueError(
          f'{component} reads feature groups {unknown} that are not defined,'
          f' available: {sorted(feature_groups)}.'
      )
    names = [n for g in self.groups for n in feature_groups[g]] + self.names
    if duplicates := _duplicates([*names, *self.random_fields]):
      raise ValueError(
          f'{component} reads features {duplicates} twice, through its'
          ' feature groups and names.'
      )
    _check_reserved(component, names, reserved)
    return names

  def check_reserved(self, component: str, reserved: Collection[str]) -> None:
    """Raises if a listed name is one of the component's own features.

    Args:
      component: Name of the component, for error messages.
      reserved: Names of the features of the component's own inputs.
    """
    _check_reserved(component, [*self.names, *self.random_fields], reserved)


@final
class ComponentFeatures(nnx.Module):
  """The features one component reads.

  Fields of the features are merged in order: the model features the
  component lists, samples of the random fields it lists, and features of
  its own inputs. A field keeps its name unless an earlier feature has one of
  that name, in which case it is prefixed by the name of its feature.
  """

  def __init__(
      self,
      *,
      features: Mapping[str, features_lib.Feature],
      sample_coords: Mapping[str, cx.Coordinate],
      own_key: str,
      own_inputs: typing.Transform,
  ):
    """Initializes the features.

    Args:
      features: Model features the component reads, by name.
      sample_coords: Coordinates of the samples of the random fields the
        component reads, by name.
      own_key: Name of the features of the component's own inputs.
      own_inputs: Maps the component's inputs to features of them.
    """
    names = [*features, *sample_coords, own_key]
    if duplicates := sorted({n for n in names if names.count(n) > 1}):
      raise ValueError(f'Feature names {duplicates} are used twice.')
    computes: dict[str, features_lib.FeatureCompute] = {
        k: f.compute for k, f in features.items()
    }
    computes |= {k: features_lib.SampleFeature(k) for k in sample_coords}
    computes[own_key] = features_lib.InputsFeature(own_inputs)
    self.computes = nnx.data(computes)
    # nnx sorts the keys of a module's dicts when it clones or jits it, so
    # the order in which fields are merged is kept apart from the dict.
    self._merge_order = tuple(computes)
    self.forcing_reads = tuple(
        read for f in features.values() for read in f.forcing_reads
    )
    self.random_fields = tuple(sample_coords)
    self._normalized = (
        *(k for k, f in features.items() if f.normalized),
        *sample_coords,
    )
    self._sample_coords = dict(sample_coords)

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    """Returns the merged fields of every feature.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of `random_fields`, by name.
    """
    # terrax's Merge names the fields; it takes transforms of the inputs.
    bound = lambda c: as_transform(lambda x: c(x, forcing_values, samples))
    merge = transforms.Merge(
        {k: bound(self.computes[k]) for k in self._merge_order}
    )
    return merge(inputs)

  def _side_input_shapes(self) -> tuple[ForcingValues, Samples]:
    samples = {
        k: cx.shape_struct_field(c) for k, c in self._sample_coords.items()
    }
    return forcings_lib.forcing_shapes(self.forcing_reads), samples

  def output_shapes(self, input_shapes: State) -> State:
    """Returns the shapes of the merged fields for inputs of `input_shapes`."""
    call = lambda module, *args: module(*args)
    return nnx.eval_shape(call, self, input_shapes, *self._side_input_shapes())

  def normalized_keys(self, input_shapes: State) -> set[str]:
    """Returns keys of fields that are already of unit scale."""
    call = lambda module, *args: module(*args)
    side_shapes = self._side_input_shapes()
    return {
        k
        for name in self._normalized
        for k in nnx.eval_shape(
            call, self.computes[name], input_shapes, *side_shapes
        )
    }


def select(
    features: Mapping[str, features_lib.Feature],
    names: Sequence[str],
    component: str,
    reads_state: bool,
) -> dict[str, features_lib.Feature]:
  """The features a component reads, checked to be available to it.

  Args:
    features: Features of the model, by name.
    names: Names of the features the component reads.
    component: Name of the component, for error messages.
    reads_state: Whether the component's inputs are model states.

  Returns:
    The selected features, by name.
  """
  if unknown := [n for n in names if n not in features]:
    raise ValueError(
        f'{component} reads features {unknown} that are not defined,'
        f' available: {sorted(features)}.'
    )
  if not reads_state:
    if stateful := [n for n in names if features[n].reads_state]:
      raise ValueError(
          f'{component} reads features {stateful} of the model state, but its'
          ' inputs are not model states.'
      )
  return {n: features[n] for n in names}


def component_features(
    *,
    component: str,
    config: ComponentFeaturesConfig,
    features: Mapping[str, features_lib.Feature],
    context: build_context.BuildContext,
    own_key: str,
    own_inputs: typing.Transform,
    reads_state: bool,
) -> ComponentFeatures:
  """Builds the features a component reads.

  Args:
    component: Name of the component, for error messages.
    config: The model features and random fields the component reads.
    features: Features of the model, by name.
    context: What the model's components are built from.
    own_key: Name of the features of the component's own inputs.
    own_inputs: Maps the component's inputs to features of them.
    reads_state: Whether the component's inputs are model states.

  Returns:
    The features.
  """
  random_fields = context.random_fields
  random_fields_lib.check_random_fields(
      component, config.random_fields, random_fields
  )
  return ComponentFeatures(
      features=select(
          features,
          config.feature_names(component, context.feature_groups, (own_key,)),
          component,
          reads_state,
      ),
      sample_coords={
          n: random_fields[n].sample_coord for n in config.random_fields
      },
      own_key=own_key,
      own_inputs=own_inputs,
  )


@final
class ColumnNetwork(nnx.Module):
  """A column network reading normalized features of a component."""

  def __init__(
      self,
      features: ComponentFeatures,
      tower: learned_transforms.ForwardTowerTransform,
  ):
    """Initializes the network.

    Args:
      features: The features of the component.
      tower: Maps the fields of `features` to the network's outputs.
    """
    self.features = features
    self.tower = tower

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the network's features read."""
    return self.features.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the network reads."""
    return self.features.random_fields

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    """Returns the outputs of the network.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of `random_fields`, by name.
    """
    return self.tower(self.features(inputs, forcing_values, samples))


def column_network(
    *,
    features: ComponentFeatures,
    input_shapes: dict[str, cx.Field],
    target_split_axes: dict[str, cx.Coordinate],
    network_factory: towers.ForwardTowerFactory,
    mesh: parallelism.Mesh,
    rngs: nnx.Rngs,
    independent_axes: tuple[cx.Coordinate, ...],
    input_clip: float,
    out_transform: typing.Transform | None,
    result_sharding_schema: str,
) -> ColumnNetwork:
  """A column network reading normalized, clipped features of a component.

  Args:
    features: The features of the component.
    input_shapes: Shapes of the component's inputs.
    target_split_axes: Output names and the axes each output spans.
    network_factory: Builds the network from input and output sizes.
    mesh: Mesh of the model.
    rngs: Random number generators for parameter initialization.
    independent_axes: Axes along which normalization statistics are separate.
    input_clip: Normalized features are clipped smoothly to this magnitude.
    out_transform: Transform of the network's outputs, if any.
    result_sharding_schema: Sharding of outputs.

  Returns:
    The network.
  """
  tower = column_networks.normalized_column_network(
      input_shapes=features.output_shapes(input_shapes),
      raw_features=transforms.Identity(),
      target_split_axes=target_split_axes,
      network_factory=network_factory,
      mesh=mesh,
      rngs=rngs,
      skip_normalization=features.normalized_keys(input_shapes),
      independent_axes=independent_axes,
      post_norm_transforms=(transforms.TanhClip(input_clip),),
      out_transform=out_transform,
      result_sharding_schema=result_sharding_schema,
  )
  return ColumnNetwork(features, tower)
