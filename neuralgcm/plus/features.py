"""Input features of learned components, configured by name.

A model declares its features once, by name, and each learned component lists
the names of the features it reads. A feature used by several components is
one module, so its parameters are shared, as are those of embeddings.

Each component also reads features of its own inputs, such as the
prognostics, which it builds itself and which are not configured here.

A feature is computed from three arguments: the inputs of the component, the
values of the forcings it declares at the time of those inputs, and samples
of random fields by name. Features hold weights and no simulation state, so
whoever calls a component slices the forcings and samples the random fields.
"""

from __future__ import annotations

import abc
from collections.abc import Collection, Iterable, Mapping, Sequence
import dataclasses
import functools
import re
from typing import Any, Protocol, final

import coordax as cx
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import registry
from neuralgcm.plus.terrax_pending import dynamic_io as pending_dynamic_io
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import feature_transforms
from terrax.core import learned_transforms
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import towers
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units
import jax_datetime as jdt

_HORIZONTAL_DIMS = ('longitude', 'latitude')
_SURFACE_PRESSURE = 'log_surface_pressure'

State = dict[str, cx.Field]
# Datasets of forcings (terrax's dynamic inputs) by key, each with `time`.
Forcings = dict[str, dict[str, cx.Field]]
# Forcing variables at one time, by dataset key and then variable name.
ForcingValues = dict[str, dict[str, cx.Field]]
# Samples of random fields by name.
Samples = dict[str, cx.Field]
RandomStates = dict[str, pending_random_processes.VectorizedRandomFieldState]


@dataclasses.dataclass(frozen=True)
class ForcingRead:
  """Variables of a forcing dataset read at the time of a component's inputs.

  Attributes:
    dataset: Key of the forcing dataset.
    coords: Coordinates of the variables read, by name, without the
      `timedelta` axis of the dataset.
  """

  dataset: str
  coords: Mapping[str, cx.Coordinate]


def _coords_by_dataset(
    reads: Iterable[ForcingRead],
) -> dict[str, dict[str, cx.Coordinate]]:
  """Returns the coordinates of the variables read from each dataset."""
  merged: dict[str, dict[str, cx.Coordinate]] = {}
  for read in reads:
    coords = merged.setdefault(read.dataset, {})
    for name, coord in read.coords.items():
      if coords.setdefault(name, coord) != coord:
        raise ValueError(
            f'Forcing {name!r} of {read.dataset!r} is read on {coord} and on'
            f' {coords[name]}.'
        )
  return merged


def sliced_forcings(
    reads: Iterable[ForcingRead], forcings: Forcings, time: cx.Field
) -> ForcingValues:
  """Returns the variables of `reads` at `time`.

  Args:
    reads: The variables to slice.
    forcings: Forcing datasets by key.
    time: The time to slice at.

  Returns:
    Each variable at the most recent time of its dataset that is not after
    `time`, by dataset key and then variable name.
  """
  return {
      dataset: pending_dynamic_io.sliced_dynamic_inputs(
          forcings, dataset, coords, time
      )
      for dataset, coords in _coords_by_dataset(reads).items()
  }


def forcings_spec(
    reads: Iterable[ForcingRead],
) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
  """Returns the specification of the forcings that `reads` slice."""
  spec = {}
  for dataset, coords in _coords_by_dataset(reads).items():
    spec |= pending_dynamic_io.dynamic_inputs_spec(dataset, coords)
  return spec


def forcing_shapes(reads: Iterable[ForcingRead]) -> ForcingValues:
  """Returns shapes of the variables of `reads` at one time."""
  return {
      dataset: {k: cx.shape_struct_field(c) for k, c in coords.items()}
      for dataset, coords in _coords_by_dataset(reads).items()
  }


def volume_variables(tracers: Sequence[str]) -> tuple[str, ...]:
  """Prognostic variables on model levels."""
  return ('divergence', 'vorticity', 'temperature', *tracers)


def state_shapes(
    grids: grids_lib.ModelGrids, tracers: Sequence[str]
) -> dict[str, cx.Field]:
  """Shapes of the prognostic state learned components read."""
  ylm_grid = grids.model.ylm_grid
  volume = cx.coords.compose(grids.levels, ylm_grid)
  time = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
  return {
      k: cx.shape_struct_field(volume) for k in volume_variables(tracers)
  } | {
      _SURFACE_PRESSURE: cx.shape_struct_field(ylm_grid),
      'time': pytree_utils.shape_structure(time),
  }


class FeatureParts:
  """Parts that the features of one model are built from.

  A feature is a named input to learned components, such as latitude,
  orography or random fields (see GLOSSARY.md). Each `FeatureConfig` builds
  its feature from these parts: build inputs such as grids, model data and
  units, and modules that several features share, such as the gradients
  transform and the land/sea mask. A shared module is built when a feature
  first uses it, and every feature of the model then uses that one module,
  so data-derived constants are held once.
  """

  def __init__(
      self,
      *,
      grids: grids_lib.ModelGrids,
      orography: orography_lib.Orographies,
      data: model_data_lib.ModelData,
      sim_units: units.SimUnits,
      tracers: Sequence[str],
      physics_timestep: np.timedelta64,
      shared_randomness: Mapping[str, RandomFieldConfig],
      rngs: nnx.Rngs,
  ):
    self.grids = grids
    self.orography = orography
    self.data = data
    self.sim_units = sim_units
    self.tracers = tuple(tracers)
    self.physics_timestep = physics_timestep
    self._shared_randomness = dict(shared_randomness)
    self.rngs = rngs

  @property
  def grid(self) -> coordinates.LonLatGrid:
    return self.grids.model.lon_lat_grid

  @property
  def mesh(self) -> parallelism.Mesh:
    return self.grids.model.mesh

  @property
  def state_shapes(self) -> dict[str, cx.Field]:
    return state_shapes(self.grids, self.tracers)

  @functools.cached_property
  def shared_randomness(self) -> dict[str, RandomField]:
    """The random fields whose samples several components read, by name."""
    return {k: c.build(self) for k, c in self._shared_randomness.items()}

  @functools.cached_property
  def gradients(self) -> transforms.ToModalWithDerivatives:
    return transforms.ToModalWithDerivatives(
        ylm_map=self.grids.model, attenuations=(0.0,)
    )

  @functools.cached_property
  def nodal_orography(self) -> orographies.Orography:
    module = orographies.Orography(grid=self.grid, rngs=self.rngs)
    module.update_from_xarray(self.data.surface, sim_units=self.sim_units)
    return module

  @functools.cached_property
  def land_sea_mask(self) -> feature_transforms.ParamFeatures:
    module = feature_transforms.ParamFeatures(
        {model_data_lib.LAND_SEA_MASK_KEY: self.grid}, rngs=self.rngs
    )
    module.update_from_xarray(
        self.data.land_sea_mask(), sim_units=self.sim_units
    )
    return module

  @functools.cached_property
  def prognostics(self) -> transforms.Sequential:
    """Prognostics with winds and horizontal gradients."""
    return transforms.Sequential([
        transforms.SelectKeys(
            volume_variables(self.tracers) + (_SURFACE_PRESSURE,)
        ),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=self.grids.model,
            compute_grads_transform=self.gradients,
        ),
    ])


class FeatureCompute(Protocol):
  """Computes the fields of a feature."""

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples, /
  ) -> State:
    """Returns the fields of the feature.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Forcing variables at the time of `inputs`.
      samples: Samples of random fields by name.
    """
    ...


class Component(Protocol):
  """A learned component: maps its inputs and side inputs to fields."""

  @property
  def forcing_reads(self) -> tuple[ForcingRead, ...]:
    """The forcing variables read."""
    ...

  @property
  def randomness(self) -> Mapping[str, RandomField]:
    """The random fields only this component reads, by feature name."""
    ...

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples, /
  ) -> State:
    """Returns the outputs of the component.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of `randomness` and of shared random fields.
    """
    ...


@final
class InputsFeature(nnx.Module):
  """A feature computed from a component's inputs alone."""

  def __init__(self, transform: typing.Transform):
    self.transform = transform

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    del forcing_values, samples  # Unused.
    return self.transform(inputs)


@final
class ForcedInputsFeature(nnx.Module):
  """A feature computed from a component's inputs and forcing variables.

  The transform is given the variables of `read` beside the inputs, in one
  dictionary.
  """

  def __init__(self, transform: typing.Transform, read: ForcingRead):
    self.transform = transform
    self.dataset = read.dataset
    self.names = tuple(read.coords)

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    del samples  # Unused.
    if clashing := sorted(set(self.names) & set(inputs)):
      raise ValueError(
          f'Forcings {clashing} of {self.dataset!r} are also inputs.'
      )
    forcing = forcing_values[self.dataset]
    return self.transform(inputs | {k: forcing[k] for k in self.names})


@final
class SampleFeature(nnx.Module):
  """The sample of a random field, as a feature of the field's name."""

  def __init__(self, name: str):
    self.name = name

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    del inputs, forcing_values  # Unused.
    return {self.name: samples[self.name]}


@dataclasses.dataclass(frozen=True)
class Feature:
  """A built feature.

  Attributes:
    compute: Computes the fields of the feature.
    normalized: Whether outputs are already of unit scale, so components do
      not normalize them.
    reads_state: Whether `compute` reads the model's prognostic state, so
      components whose inputs are not model states cannot use it.
    forcing_reads: The forcing variables `compute` reads.
  """

  compute: FeatureCompute
  normalized: bool
  reads_state: bool
  forcing_reads: tuple[ForcingRead, ...]


def _feature_of_inputs(
    transform: typing.Transform, *, normalized: bool, reads_state: bool
) -> Feature:
  return Feature(
      InputsFeature(transform),
      normalized=normalized,
      reads_state=reads_state,
      forcing_reads=(),
  )


def _constant_feature(transform: typing.Transform) -> Feature:
  """A feature of unnormalized fields that do not depend on the state."""
  return _feature_of_inputs(transform, normalized=False, reads_state=False)


class FeatureConfig(abc.ABC):
  """Configuration of a feature."""

  @abc.abstractmethod
  def build(self, name: str, parts: FeatureParts) -> Feature:
    """Builds the feature; `name` names its outputs where it defines them."""


FEATURES: registry.Registry[FeatureConfig] = registry.Registry('Feature')


@FEATURES.register('latitude')
@dataclasses.dataclass
class LatitudeConfig(FeatureConfig):
  """Cosine and sine of latitude."""

  def build(self, name, parts):
    return _constant_feature(feature_transforms.LatitudeFeatures(parts.grid))


@FEATURES.register('radiation')
@dataclasses.dataclass
class RadiationConfig(FeatureConfig):
  """Incoming top-of-atmosphere solar radiation at the input time."""

  def build(self, name, parts):
    return _constant_feature(
        feature_transforms.RadiationFeatures(grid=parts.grid)
    )


@FEATURES.register('orography')
@dataclasses.dataclass
class OrographyConfig(FeatureConfig):
  """Orography from data on the model's nodal grid."""

  def build(self, name, parts):
    return _constant_feature(
        feature_transforms.OrographyFeatures(parts.nodal_orography)
    )


@FEATURES.register('orography_gradients')
@dataclasses.dataclass
class OrographyGradientsConfig(FeatureConfig):
  """Horizontal gradients and Laplacian of the model's orography."""

  def build(self, name, parts):
    return _constant_feature(
        feature_transforms.OrographyWithGradsFeatures(
            parts.orography.model,
            compute_gradients_transform=parts.gradients,
            include_raw_orography=False,
        )
    )


@FEATURES.register('land_sea_mask')
@dataclasses.dataclass
class LandSeaMaskConfig(FeatureConfig):
  """Land fraction from data."""

  def build(self, name, parts):
    return _constant_feature(parts.land_sea_mask)


@FEATURES.register('learned')
@dataclasses.dataclass
class LearnedFieldConfig(FeatureConfig):
  """Learned fields, constant in time, output under the feature's name.

  Parameters:
    size: Number of fields.
  """

  size: int

  def __post_init__(self):
    networks.check_positive(size=self.size)

  def build(self, name, parts):
    axis = cx.SizedAxis(f'{name}_axis', self.size)
    return _constant_feature(
        feature_transforms.ParamFeatures(
            coords={name: cx.coords.compose(axis, parts.grid)},
            # Annotated as an instance type, but called as a class.
            param_type=nnx.Param,  # pyrefly: ignore[bad-argument-type]
            initializer=nnx.initializers.truncated_normal(stddev=1.0),
            rngs=parts.rngs,
        )
    )


@FEATURES.register('level_cnn_embedding')
@dataclasses.dataclass
class LevelCnnEmbeddingConfig(FeatureConfig):
  """Embeddings of each column's prognostics by a CNN along the levels.

  Outputs `size` fields, named `{name}_{i}`.

  Parameters:
    size: Number of embedding fields.
    network: CNN along the levels.
  """

  size: int
  network: networks.LevelCnnConfig

  def __post_init__(self):
    networks.check_positive(size=self.size)

  def build(self, name, parts):
    levels = parts.grids.levels
    raw_features = transforms.Sequential([
        transforms.Sequential([
            transforms.SelectKeys(
                list(volume_variables(parts.tracers)), strict=True
            ),
            atm_transforms.PrognosticsWithVelocityAndGrads(
                ylm_map=parts.grids.model
            ),
        ]),
        transforms.MergeFromSource(
            atm_transforms.PressureFeatures(
                ylm_map=parts.grids.model,
                levels=levels,
                sim_units=parts.sim_units,
            )
        ),
        transforms.ExpandDims(axis=cx.DummyAxis('feature', 1), loc=levels),
    ])
    network = normalized_column_network(
        input_shapes=parts.state_shapes,
        raw_features=raw_features,
        target_split_axes={
            f'{name}_{i}': cx.Scalar() for i in range(self.size)
        },
        network_factory=self.network.column_network_factory(levels),
        levels=levels,
        mesh=parts.mesh,
        rngs=parts.rngs,
        # Embeddings are scaled to roughly unit size.
        out_transform=transforms.StandardizeFields(
            shifts=cx.field(0.0), scales=cx.field(5.0)
        ),
        result_sharding_schema='horizontal',
    )
    return _feature_of_inputs(network, normalized=True, reads_state=True)


_SEA_SURFACE_TEMPERATURE = 'sea_surface_temperature'
_SEA_ICE_COVER = 'sea_ice_cover'


@FEATURES.register('land_sea_ice_embedding')
@dataclasses.dataclass
class LandSeaIceEmbeddingConfig(FeatureConfig):
  """Surface embedding blended from land, open sea and sea ice networks.

  Over open sea, a column network embeds sea surface temperature and sea ice
  cover. Over land and sea ice, a second column network embeds sea ice cover
  and the lowest level's
  prognostics. The two are blended by land fraction and sea ice cover into
  one embedding output under the feature's name.

  Parameters:
    size: Size of the embedding.
    network: Network of each of the two column networks.
    forcing_key: Key of the forcing dataset with sea surface temperature and
      sea ice cover.
    input_clip: Normalized inputs are clipped smoothly to this magnitude.
  """

  size: int
  network: networks.NetworkSelector
  forcing_key: str
  input_clip: float = 15.0

  def __post_init__(self):
    networks.check_positive(size=self.size, input_clip=self.input_clip)

  def build(self, name, parts):
    grid = parts.grid
    read = ForcingRead(
        self.forcing_key, {_SEA_SURFACE_TEMPERATURE: grid, _SEA_ICE_COVER: grid}
    )
    input_shapes = parts.state_shapes | forcing_shapes([read])[read.dataset]
    sst = transforms.SelectKeys([_SEA_SURFACE_TEMPERATURE])
    sea_ice = transforms.SelectKeys([_SEA_ICE_COVER])
    lowest_level = transforms.Sequential([
        transforms.SelectKeys(['temperature', 'specific_humidity']),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=parts.grids.model
        ),
        transforms.Isel({parts.grids.levels.dims[0]: -1}),
    ])
    expand = transforms.ExpandDims(axis=cx.DummyAxis('feature', 1), loc=grid)
    sea_features = transforms.Sequential([
        sea_ice,
        transforms.MergeFromSource(sst),
        transforms.FillNaNs(value='mean'),
        expand,
    ])
    surface_level_features = transforms.Sequential([
        sea_ice,
        transforms.MergeFromSource(lowest_level),
        transforms.FillNaNs(value=0.0),
        expand,
    ])
    clip = transforms.TanhClip(self.input_clip)
    axis = cx.SizedAxis(f'{name}_axis', self.size)

    def column_network(raw_features):
      return normalized_column_network(
          input_shapes=input_shapes,
          raw_features=raw_features,
          target_split_axes={name: axis},
          network_factory=self.network.column_network_factory(),
          mesh=parts.mesh,
          rngs=parts.rngs,
          post_norm_transforms=(clip,),
          result_sharding_schema='horizontal',
      )

    sea_network = column_network(sea_features)
    ice_network = column_network(surface_level_features)
    towers_transform = learned_transforms.LandSeaIceTowersTransform(
        land_transform=ice_network,
        sea_transform=sea_network,
        sea_ice_transform=ice_network,
        land_sea_mask_transform=parts.land_sea_mask,
        sea_ice_value_transform=sea_ice,
        mesh=parts.mesh,
    )
    return Feature(
        ForcedInputsFeature(towers_transform, read),
        normalized=False,
        reads_state=True,
        forcing_reads=(read,),
    )


@dataclasses.dataclass
class FeatureSelector:
  """A feature chosen by type name.

  Parameters:
    type: Registered feature type, e.g. `latitude`.
    config: Parameters of the feature type.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    self._feature = FEATURES.from_dict(self.type, self.config)

  def build(self, name: str, parts: FeatureParts) -> Feature:
    return self._feature.build(name, parts)


@dataclasses.dataclass
class RandomFieldConfig:
  """Gaussian random fields over a range of length and time scales.

  Not a registered feature: a random process is advanced by the component
  that owns it, so each learned component configures its own randomness.

  Parameters:
    n_fields: Number of fields, with scales spaced between the extremes.
    min_time_hours: Shortest correlation time.
    max_time_hours: Longest correlation time.
    min_length_km: Shortest correlation length.
    max_length_km: Longest correlation length.
    power: Power of the spectral variance profile.
  """

  n_fields: int = 20
  min_time_hours: float = 1
  max_time_hours: float = 117
  min_length_km: float = 85
  max_length_km: float = 10_000
  power: float = 4.0

  def __post_init__(self):
    networks.check_positive(
        n_fields=self.n_fields,
        min_time_hours=self.min_time_hours,
        min_length_km=self.min_length_km,
    )
    if self.min_time_hours > self.max_time_hours:
      raise ValueError(
          f'min_time_hours {self.min_time_hours} exceeds max_time_hours'
          f' {self.max_time_hours}.'
      )
    if self.min_length_km > self.max_length_km:
      raise ValueError(
          f'min_length_km {self.min_length_km} exceeds max_length_km'
          f' {self.max_length_km}.'
      )

  def build(self, parts: FeatureParts) -> RandomField:
    """Builds the random fields, advanced every physics timestep."""
    field = pending_random_processes.FunctionalVectorizedGaussianRandomField
    return RandomField(
        field.with_range_of_scales(
            ylm_map=parts.grids.model,
            dt=parts.physics_timestep,
            sim_units=parts.sim_units,
            n_fields=self.n_fields,
            min_time_hrs=self.min_time_hours,
            max_time_hrs=self.max_time_hours,
            min_length_km=self.min_length_km,
            max_length_km=self.max_length_km,
            power=self.power,
            correlation_time_type=nnx.Param,
            correlation_length_type=nnx.Param,
        ),
        parts.grid,
    )


@final
class RandomField(nnx.Module):
  """Random fields sampled on a grid, whose state is held by the caller."""

  def __init__(
      self,
      process: pending_random_processes.FunctionalVectorizedGaussianRandomField,
      coord: cx.Coordinate,
  ):
    """Initializes the random fields.

    Args:
      process: The random process.
      coord: The grid samples are evaluated on.
    """
    self.process = process
    self.coord = coord

  def initial_state(
      self, rng: cx.Field
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns an unconditional sample of the process as a state."""
    return self.process.initial_state(rng)

  def advanced_state(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> pending_random_processes.VectorizedRandomFieldState:
    """Returns `state` advanced by one step of the process."""
    return self.process.advanced_state(state)

  def sample(
      self, state: pending_random_processes.VectorizedRandomFieldState
  ) -> cx.Field:
    """Returns the sample of `state` on `coord`."""
    return self.process.values_of_state(state, self.coord)

  @property
  def sample_coord(self) -> cx.Coordinate:
    """The coordinate of samples: the fields' axis and `coord`."""
    shape = jax.eval_shape(
        lambda key: self.sample(self.initial_state(cx.field(key))),
        jax.random.key(0),
    )
    return shape.coordinate


def initial_random_states(
    fields: Mapping[str, RandomField], rng: cx.Field
) -> RandomStates:
  """Returns initial states of `fields`, from keys split from `rng` in order."""
  if not fields:
    return {}
  split = lambda k: tuple(jax.random.split(k, len(fields)))
  keys = cx.cmap(split)(rng)
  return {
      name: field.initial_state(key)
      for (name, field), key in zip(fields.items(), keys)
  }


def advanced_random_states(
    fields: Mapping[str, RandomField], states: RandomStates
) -> RandomStates:
  """Returns `states` of `fields` advanced by one step."""
  return {k: field.advanced_state(states[k]) for k, field in fields.items()}


def random_samples(
    fields: Mapping[str, RandomField], states: RandomStates
) -> Samples:
  """Returns the samples of `states` of `fields`, by name."""
  return {k: field.sample(states[k]) for k, field in fields.items()}


def check_input_names(
    component: str,
    features: Sequence[str],
    randomness: Collection[str],
    shared_randomness: Sequence[str],
    reserved: Collection[str],
) -> None:
  """Raises if a component reads a feature name twice or a reserved name.

  Args:
    component: Name of the component, for error messages.
    features: Names of model features read.
    randomness: Names of the component's own random fields.
    shared_randomness: Names of shared random processes read.
    reserved: Names of the component's implicit features.
  """
  names = [*features, *randomness, *shared_randomness]
  if duplicates := sorted({n for n in names if names.count(n) > 1}):
    raise ValueError(f'{component} reads features {duplicates} twice.')
  if used := sorted(set(names) & set(reserved)):
    raise ValueError(
        f'{component} feature names {used} are reserved for its own inputs.'
    )


def check_shared_randomness(
    component: str, names: Sequence[str], available: Collection[str]
) -> None:
  """Raises if a component reads shared random fields not in `available`.

  Args:
    component: Name of the component, for error messages.
    names: Names of the shared random fields the component reads.
    available: Names of the model's shared random fields.
  """
  if unknown := [n for n in names if n not in available]:
    raise ValueError(
        f'{component} reads shared randomness {unknown} that is not defined,'
        f' available: {sorted(available)}.'
    )


@final
class ComponentFeatures(nnx.Module):
  """The features one component reads, and the random fields it owns.

  Fields of the features are merged in order: the model features the
  component lists, samples of its own random fields, samples of shared random
  fields, and features of its own inputs. A field keeps its name unless an
  earlier feature has one of that name, in which case it is prefixed by the
  name of its feature.
  """

  def __init__(
      self,
      *,
      features: Mapping[str, Feature],
      randomness: Mapping[str, RandomField],
      shared_sample_coords: Mapping[str, cx.Coordinate],
      own_key: str,
      own_inputs: typing.Transform,
  ):
    """Initializes the features.

    Args:
      features: Model features the component reads, by name.
      randomness: The component's own random fields, by feature name.
      shared_sample_coords: Coordinates of the samples of the shared random
        fields the component reads, by name.
      own_key: Name of the features of the component's own inputs.
      own_inputs: Maps the component's inputs to features of them.
    """
    sample_names = [*randomness, *shared_sample_coords]
    names = [*features, *sample_names, own_key]
    if duplicates := sorted({n for n in names if names.count(n) > 1}):
      raise ValueError(f'Feature names {duplicates} are used twice.')
    computes: dict[str, FeatureCompute] = {
        k: f.compute for k, f in features.items()
    }
    computes |= {k: SampleFeature(k) for k in sample_names}
    computes[own_key] = InputsFeature(own_inputs)
    self.computes = nnx.data(computes)
    self.randomness = nnx.data(dict(randomness))
    self.forcing_reads = tuple(
        read for f in features.values() for read in f.forcing_reads
    )
    self.shared_randomness = tuple(shared_sample_coords)
    self._normalized = (
        *(k for k, f in features.items() if f.normalized),
        *sample_names,
    )
    self._sample_coords = {
        k: field.sample_coord for k, field in randomness.items()
    } | dict(shared_sample_coords)

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    """Returns the merged fields of every feature.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of the component's own and of shared random fields.
    """
    # terrax's Merge names the fields; it takes transforms of the inputs.
    bound = lambda c: lambda inputs: c(inputs, forcing_values, samples)
    merge = transforms.Merge(
        # Merge only calls its transforms here, so plain functions suffice
        # for its `Transform` type, whose `output_shapes` they lack.
        {k: bound(c) for k, c in self.computes.items()}  # pyrefly: ignore[bad-argument-type]
    )
    return merge(inputs)

  def _side_input_shapes(self) -> tuple[ForcingValues, Samples]:
    samples = {
        k: cx.shape_struct_field(c) for k, c in self._sample_coords.items()
    }
    return forcing_shapes(self.forcing_reads), samples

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


def component_features(
    *,
    component: str,
    features: Mapping[str, Feature],
    names: Sequence[str],
    randomness: Mapping[str, RandomFieldConfig],
    shared_randomness: Sequence[str],
    parts: FeatureParts,
    own_key: str,
    own_inputs: typing.Transform,
    reads_state: bool,
) -> ComponentFeatures:
  """Builds the features a component reads.

  Args:
    component: Name of the component, for error messages.
    features: Features of the model, by name.
    names: Names of the model features the component reads.
    randomness: The component's own random fields, by feature name.
    shared_randomness: Names of the shared random fields it reads.
    parts: Parts that the features of the model are built from.
    own_key: Name of the features of the component's own inputs.
    own_inputs: Maps the component's inputs to features of them.
    reads_state: Whether the component's inputs are model states.

  Returns:
    The features.
  """
  shared = parts.shared_randomness
  if unknown := [n for n in shared_randomness if n not in shared]:
    raise ValueError(
        f'{component} reads shared randomness {unknown} that is not defined,'
        f' available: {sorted(shared)}.'
    )
  return ComponentFeatures(
      features=select(features, names, component, reads_state),
      randomness={name: c.build(parts) for name, c in randomness.items()},
      shared_sample_coords={
          n: shared[n].sample_coord for n in shared_randomness
      },
      own_key=own_key,
      own_inputs=own_inputs,
  )


def build_features(
    configs: Mapping[str, FeatureSelector], parts: FeatureParts
) -> dict[str, Feature]:
  """Builds each named feature once."""
  return {name: c.build(name, parts) for name, c in configs.items()}


def select(
    features: Mapping[str, Feature],
    names: Sequence[str],
    component: str,
    reads_state: bool,
) -> dict[str, Feature]:
  """The features a component reads, checked to be available to it.

  Args:
    features: Features of the model, by name.
    names: Names of the features the component reads.
    component: Name of the component, for error messages.
    reads_state: Whether the component's inputs are model states.

  Returns:
    The selected features, by name.
  """
  if duplicates := sorted({n for n in names if names.count(n) > 1}):
    raise ValueError(f'{component} lists features {duplicates} twice.')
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


def stream_norm(
    feature_shapes: dict[str, cx.Field],
    independent_axes: tuple[cx.Coordinate, ...],
    skip: Collection[str] = (),
) -> transforms.StreamNorm:
  """Normalizes features by statistics accumulated over training data.

  Args:
    feature_shapes: Shapes of the features to normalize.
    independent_axes: Axes along which statistics are separate, e.g. levels.
    skip: Keys of features left unnormalized.

  Returns:
    The normalization.
  """
  exclude = None
  if skip:
    exclude = '^(' + '|'.join(re.escape(k) for k in sorted(skip)) + ')$'
  return transforms.StreamNorm.for_inputs_struct(
      inputs_struct=feature_shapes,
      independent_axes=independent_axes,
      epsilon=1e-11,
      exclude_regex=exclude,
      skip_unspecified=True,
  )


def concat_dims(
    feature_shapes: dict[str, cx.Field],
    levels: cx.Coordinate | None = None,
) -> tuple[str, ...]:
  """Feature dimensions folded into a column network's input channels.

  Every dimension other than the horizontal ones, which the network is
  repeated over, and `levels`, if the network operates along levels.
  """
  for name, f in feature_shapes.items():
    if len(f.named_dims) != len(f.dims):
      raise ValueError(
          f'Feature {name!r} has unnamed dimensions, dims: {f.dims}.'
      )
  kept = set(_HORIZONTAL_DIMS) | set(levels.dims if levels else ())
  return tuple(
      sorted({d for f in feature_shapes.values() for d in f.named_dims} - kept)
  )


def normalized_column_network(
    *,
    input_shapes: dict[str, cx.Field],
    raw_features: typing.Transform,
    target_split_axes: dict[str, cx.Coordinate],
    network_factory: towers.ForwardTowerFactory,
    mesh: parallelism.Mesh,
    rngs: nnx.Rngs,
    skip_normalization: Collection[str] = (),
    independent_axes: tuple[cx.Coordinate, ...] = (),
    levels: cx.Coordinate | None = None,
    post_norm_transforms: Sequence[typing.Transform] = (),
    out_transform: typing.Transform | None = None,
    result_sharding_schema: str = 'vertical',
) -> learned_transforms.ForwardTowerTransform:
  """A column network reading normalized features of its inputs.

  Args:
    input_shapes: Shapes of the network's inputs.
    raw_features: Maps inputs to features.
    target_split_axes: Output names and the axes each output spans.
    network_factory: Builds the network from input and output sizes.
    mesh: Mesh of the model.
    rngs: Random number generators for parameter initialization.
    skip_normalization: Keys of features that are not normalized.
    independent_axes: Axes along which normalization statistics are separate.
    levels: Levels the network operates along, as a CNN along levels does,
      rather than folded into its input channels.
    post_norm_transforms: Transforms of normalized features, e.g. a clip.
    out_transform: Transform of the network's outputs.
    result_sharding_schema: Sharding of outputs.

  Returns:
    The network, as a terrax `ForwardTowerTransform`.
  """
  feature_shapes = raw_features.output_shapes(input_shapes)
  norm = stream_norm(feature_shapes, independent_axes, skip_normalization)
  return learned_transforms.ForwardTowerTransform.build_using_factories(
      input_shapes=input_shapes,
      target_split_axes=target_split_axes,
      tower_factory=network_factory,
      concat_dims=concat_dims(feature_shapes, levels),
      inputs_transform=transforms.Sequential(
          [raw_features, norm, *post_norm_transforms]
      ),
      out_transform=out_transform or transforms.Identity(),
      feature_sharding_schema='horizontal',
      result_sharding_schema=result_sharding_schema,
      mesh=mesh,
      rngs=rngs,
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
  def forcing_reads(self) -> tuple[ForcingRead, ...]:
    """The forcing variables the network's features read."""
    return self.features.forcing_reads

  @property
  def randomness(self) -> dict[str, RandomField]:
    """The random fields only this network reads, by feature name."""
    return self.features.randomness

  def __call__(
      self, inputs: State, forcing_values: ForcingValues, samples: Samples
  ) -> State:
    """Returns the outputs of the network.

    Args:
      inputs: Inputs of the component, including `time`.
      forcing_values: Variables of `forcing_reads` at the time of `inputs`.
      samples: Samples of `randomness` and of shared random fields.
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
  tower = normalized_column_network(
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
