"""Input features of learned components, configured by name.

A model declares its features once, by name, and each learned component lists
the names of the features it reads. A feature used by several components is
one module, so its parameters are shared, as are those of embeddings.

Each component also reads features of its own inputs, such as the
prognostics, which it builds itself and which are not configured here.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import functools
import re
from typing import Any, final

import coordax as cx
from flax import nnx
import numpy as np
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import registry
from neuralgcm.plus import shared_values as shared_values_lib
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import learned_transforms
from terrax.core import observation_operators
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import random_processes
from terrax.core import towers
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units
import jax_datetime as jdt

_HORIZONTAL_DIMS = ('longitude', 'latitude')
_SURFACE_PRESSURE = 'log_surface_pressure'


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


class ValueReaders(abc.ABC):
  """Reads by components of values that other components of a model compute.

  Several components may read one random process, and operators read values
  of tendency diagnostics. A plus `Model` shares these values through
  `shared_values`, while terrax models share the modules that compute them.
  """

  @abc.abstractmethod
  def shared_randomness(
      self, name: str, parts: FeatureParts
  ) -> transforms.TransformABC:
    """Features of the sample of the shared random process `name`."""

  @abc.abstractmethod
  def water_budget(
      self,
      parts: FeatureParts,
      *,
      var_to_constrain: str,
      precipitation_key: str,
      evaporation_key: str,
  ) -> transforms.TransformABC:
    """Constraint of a variable by the model's precipitation plus evaporation.

    The precipitation plus evaporation rate is the value of a tendency
    diagnostic, see `ConstrainWaterBudget`.
    """

  @abc.abstractmethod
  def diagnostic_operator(
      self, diagnostic: diagnostics.DiagnosticModule, parts: FeatureParts
  ) -> typing.ObservationOperator:
    """Operator observing the values of the tendency diagnostic."""

  @abc.abstractmethod
  def tendency_diagnostic(
      self, name: str, build: Callable[[], diagnostics.DiagnosticModule]
  ) -> diagnostics.DiagnosticModule:
    """The tendency diagnostic `name`, which `build` builds.

    Readers that built the diagnostic earlier, to read its values, return
    that instance, so components read the diagnostic the model updates.
    """


@final
class SharedValueReaders(ValueReaders):
  """Reads of values shared by a plus `Model`, see `shared_values`."""

  def shared_randomness(self, name, parts):
    return shared_values_lib.SharedValueFeatures(parts.shared_values, [name])

  def water_budget(
      self, parts, *, var_to_constrain, precipitation_key, evaporation_key
  ):
    return shared_values_lib.ConstrainWaterBudget(
        parts.shared_values,
        var_to_constrain=var_to_constrain,
        precipitation_key=precipitation_key,
        evaporation_key=evaporation_key,
    )

  def diagnostic_operator(self, diagnostic, parts):
    names = nnx_adapter.NnxAdapter(diagnostic).diagnostic_value_names()
    return observation_operators.TransformObservationOperator(
        shared_values_lib.SharedValueFeatures(
            parts.shared_values, sorted(names)
        )
    )

  def tendency_diagnostic(self, name, build):
    # Components read the diagnostic's values from the shared values, so
    # each diagnostic is built once, here.
    del name  # unused
    return build()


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
      rngs: nnx.Rngs,
      readers: ValueReaders | None = None,
  ):
    """Initializes the parts.

    Args:
      grids: Model grids.
      orography: Orographies of the model and dynamical core grids.
      data: Values derived from data, on the model's grids.
      sim_units: Units used for nondimensionalization.
      tracers: Names of tracers in the prognostic state.
      physics_timestep: Interval between learned physics evaluations.
      rngs: Random number generators for parameter initialization.
      readers: Reads of values other components compute. Defaults to the
        shared values of a plus `Model`.
    """
    self.readers = readers or SharedValueReaders()
    self.grids = grids
    self.orography = orography
    self.data = data
    self.sim_units = sim_units
    self.tracers = tuple(tracers)
    self.physics_timestep = physics_timestep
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
  def shared_values(self) -> shared_values_lib.SharedValues:
    """The shared values of the model, see `shared_values`."""
    return shared_values_lib.SharedValues()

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


@dataclasses.dataclass(frozen=True)
class Feature:
  """A built feature.

  Attributes:
    transform: Maps a component's inputs to feature fields.
    normalized: Whether outputs are already of unit scale, so components do
      not normalize them.
    reads_state: Whether the transform reads the model's prognostic state, so
      components whose inputs are not model states cannot use it.
  """

  transform: typing.Transform
  normalized: bool = False
  reads_state: bool = False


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
    return Feature(feature_transforms.LatitudeFeatures(parts.grid))


@FEATURES.register('radiation')
@dataclasses.dataclass
class RadiationConfig(FeatureConfig):
  """Incoming top-of-atmosphere solar radiation at the input time."""

  def build(self, name, parts):
    return Feature(feature_transforms.RadiationFeatures(grid=parts.grid))


@FEATURES.register('orography')
@dataclasses.dataclass
class OrographyConfig(FeatureConfig):
  """Orography from data on the model's nodal grid."""

  def build(self, name, parts):
    return Feature(feature_transforms.OrographyFeatures(parts.nodal_orography))


@FEATURES.register('orography_gradients')
@dataclasses.dataclass
class OrographyGradientsConfig(FeatureConfig):
  """Horizontal gradients and Laplacian of the model's orography."""

  def build(self, name, parts):
    return Feature(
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
    return Feature(parts.land_sea_mask)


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
    return Feature(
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
    return Feature(network, normalized=True, reads_state=True)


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
    sst = feature_transforms.DynamicInputFeatures(
        (_SEA_SURFACE_TEMPERATURE,),
        dynamic_io.DynamicInputSlice(
            keys_to_coords={_SEA_SURFACE_TEMPERATURE: grid},
            observation_key=self.forcing_key,
        ),
    )
    sea_ice = feature_transforms.DynamicInputFeatures(
        (_SEA_ICE_COVER,),
        dynamic_io.DynamicInputSlice(
            keys_to_coords={_SEA_ICE_COVER: grid},
            observation_key=self.forcing_key,
        ),
    )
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
          input_shapes=parts.state_shapes,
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
    return Feature(
        learned_transforms.LandSeaIceTowersTransform(
            land_transform=ice_network,
            sea_transform=sea_network,
            sea_ice_transform=ice_network,
            land_sea_mask_transform=parts.land_sea_mask,
            sea_ice_value_transform=sea_ice,
            mesh=parts.mesh,
        ),
        reads_state=True,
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

  def build(
      self, parts: FeatureParts
  ) -> random_processes.VectorizedGaussianRandomField:
    """Builds the random fields, advanced every physics timestep."""
    return random_processes.VectorizedGaussianRandomField.with_range_of_scales(
        ylm_map=parts.grids.model,
        dt=parts.physics_timestep,
        sim_units=parts.sim_units,
        n_fields=self.n_fields,
        # Annotated as int, but used only as `x ** (1 / power)`.
        min_time_hrs=self.min_time_hours,  # pyrefly: ignore[bad-argument-type]
        max_time_hrs=self.max_time_hours,  # pyrefly: ignore[bad-argument-type]
        min_length_km=self.min_length_km,  # pyrefly: ignore[bad-argument-type]
        max_length_km=self.max_length_km,  # pyrefly: ignore[bad-argument-type]
        power=self.power,
        correlation_time_type=nnx.Param,
        correlation_length_type=nnx.Param,
        rngs=parts.rngs,
    )

  def build_transform(
      self, name: str, parts: FeatureParts
  ) -> feature_transforms.RandomnessFeatures:
    """Builds the transform returning random fields under `name`."""
    return feature_transforms.RandomnessFeatures(
        random_process=self.build(parts),
        coord=parts.grid,
        feature_name=name,
    )

  def build_feature(self, name: str, parts: FeatureParts) -> Feature:
    """Builds random fields read as a feature named `name`."""
    return Feature(self.build_transform(name, parts), normalized=True)


def shared_randomness_feature(name: str, parts: FeatureParts) -> Feature:
  """The sample of the model's shared random process `name`, as a feature."""
  return Feature(parts.readers.shared_randomness(name, parts), normalized=True)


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


def component_features(
    *,
    component: str,
    features: Mapping[str, Feature],
    names: Sequence[str],
    randomness: Mapping[str, RandomFieldConfig],
    shared_randomness: Sequence[str],
    parts: FeatureParts,
    reads_state: bool = True,
) -> dict[str, Feature]:
  """The features a component reads besides those of its own inputs.

  Args:
    component: Name of the component, for error messages.
    features: Features of the model, by name.
    names: Names of the model features the component reads.
    randomness: The component's own random fields, by feature name.
    shared_randomness: Names of the shared random processes it reads.
    parts: Parts that the features of the model are built from.
    reads_state: Whether the component's inputs are model states.

  Returns:
    The features, by name.
  """
  selected = select(features, names, component, reads_state)
  selected |= {
      name: c.build_feature(name, parts) for name, c in randomness.items()
  }
  selected |= {
      name: shared_randomness_feature(name, parts) for name in shared_randomness
  }
  return selected


def build_features(
    configs: Mapping[str, FeatureSelector], parts: FeatureParts
) -> dict[str, Feature]:
  """Builds each named feature once."""
  return {name: c.build(name, parts) for name, c in configs.items()}


def select(
    features: Mapping[str, Feature],
    names: Sequence[str],
    component: str,
    reads_state: bool = True,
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


def normalized_keys(
    features: Mapping[str, Feature], input_shapes: dict[str, cx.Field]
) -> set[str]:
  """Output keys of features whose outputs are already of unit scale."""
  return {
      k
      for f in features.values()
      if f.normalized
      for k in f.transform.output_shapes(input_shapes)
  }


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
