"""Input features of learned components, configured by name.

A model declares its features once, by name, and each learned component lists
the names of the features it reads (see `components`). A feature used by
several components is one module, so its parameters are shared, as are those
of embeddings.

A feature is computed from the three arguments every learned component is
called with: the inputs of the component, the values of the forcings it
declares at the time of those inputs, and samples of random fields by name.
Features hold weights and no simulation state.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any, Protocol, final

import coordax as cx
from flax import nnx
from neuralgcm.plus import build_context
from neuralgcm.plus import column_networks
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import networks
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import registry
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import feature_transforms
from terrax.core import learned_transforms
from terrax.core import transforms
from terrax.core import typing

State = prognostics_lib.State
ForcingRead = forcings_lib.ForcingRead
ForcingValues = forcings_lib.ForcingValues
Samples = random_fields_lib.Samples
# Default magnitude normalized inputs of column networks are clipped to.
DEFAULT_INPUT_CLIP = 15.0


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
  def build(self, name: str, context: build_context.BuildContext) -> Feature:
    """Builds the feature; `name` names its outputs where it defines them."""


FEATURES: registry.Registry[FeatureConfig] = registry.Registry('Feature')


@FEATURES.register('latitude')
@dataclasses.dataclass
class LatitudeConfig(FeatureConfig):
  """Cosine and sine of latitude."""

  def build(self, name, context):
    return _constant_feature(feature_transforms.LatitudeFeatures(context.grid))


@FEATURES.register('toa_insolation')
@dataclasses.dataclass
class ToaInsolationConfig(FeatureConfig):
  """Incoming solar radiation at the top of the atmosphere.

  The instantaneous flux at the time of the inputs, computed from that time
  and each column's longitude and latitude, and divided by its largest value
  over a year, so it is between 0 and 1 and zero at night. Its field is
  named `radiation`, the name terrax gives it.
  """

  def build(self, name, context):
    return _constant_feature(
        feature_transforms.RadiationFeatures(grid=context.grid)
    )


@FEATURES.register('orography')
@dataclasses.dataclass
class OrographyConfig(FeatureConfig):
  """Orography from data on the model's nodal grid."""

  def build(self, name, context):
    return _constant_feature(
        feature_transforms.OrographyFeatures(context.nodal_orography)
    )


@FEATURES.register('orography_gradients')
@dataclasses.dataclass
class OrographyGradientsConfig(FeatureConfig):
  """Horizontal gradients and Laplacian of the model's orography."""

  def build(self, name, context):
    return _constant_feature(
        feature_transforms.OrographyWithGradsFeatures(
            context.orography.model,
            compute_gradients_transform=context.gradients,
            include_raw_orography=False,
        )
    )


@FEATURES.register('land_sea_mask')
@dataclasses.dataclass
class LandSeaMaskConfig(FeatureConfig):
  """Land fraction from data."""

  def build(self, name, context):
    return _constant_feature(context.land_sea_mask)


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

  def build(self, name, context):
    axis = cx.SizedAxis(f'{name}_axis', self.size)
    return _constant_feature(
        feature_transforms.ParamFeatures(
            coords={name: cx.coords.compose(axis, context.grid)},
            # Annotated as an instance type, but called as a class.
            param_type=nnx.Param,  # pyrefly: ignore[bad-argument-type]
            initializer=nnx.initializers.truncated_normal(stddev=1.0),
            rngs=context.rngs,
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

  def build(self, name, context):
    levels = context.grids.levels
    raw_features = transforms.Sequential([
        transforms.Sequential([
            transforms.SelectKeys(
                list(prognostics_lib.volume_variables(context.tracers)),
                strict=True,
            ),
            atm_transforms.PrognosticsWithVelocityAndGrads(
                ylm_map=context.grids.model
            ),
        ]),
        transforms.MergeFromSource(
            atm_transforms.PressureFeatures(
                ylm_map=context.grids.model,
                levels=levels,
                sim_units=context.sim_units,
            )
        ),
        transforms.ExpandDims(axis=cx.DummyAxis('feature', 1), loc=levels),
    ])
    network = column_networks.normalized_column_network(
        input_shapes=context.state_shapes,
        raw_features=raw_features,
        target_split_axes={
            f'{name}_{i}': cx.Scalar() for i in range(self.size)
        },
        network_factory=self.network.column_network_factory(levels),
        levels=levels,
        mesh=context.mesh,
        rngs=context.rngs,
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
  input_clip: float = DEFAULT_INPUT_CLIP

  def __post_init__(self):
    networks.check_positive(size=self.size, input_clip=self.input_clip)

  def build(self, name, context):
    grid = context.grid
    read = ForcingRead(
        self.forcing_key, {_SEA_SURFACE_TEMPERATURE: grid, _SEA_ICE_COVER: grid}
    )
    input_shapes = (
        context.state_shapes | forcings_lib.forcing_shapes([read])[read.dataset]
    )
    sst = transforms.SelectKeys([_SEA_SURFACE_TEMPERATURE])
    sea_ice = transforms.SelectKeys([_SEA_ICE_COVER])
    lowest_level = transforms.Sequential([
        transforms.SelectKeys(['temperature', 'specific_humidity']),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=context.grids.model
        ),
        transforms.Isel({context.grids.levels.dims[0]: -1}),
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
      return column_networks.normalized_column_network(
          input_shapes=input_shapes,
          raw_features=raw_features,
          target_split_axes={name: axis},
          network_factory=self.network.column_network_factory(),
          mesh=context.mesh,
          rngs=context.rngs,
          post_norm_transforms=(clip,),
          result_sharding_schema='horizontal',
      )

    sea_network = column_network(sea_features)
    ice_network = column_network(surface_level_features)
    towers_transform = learned_transforms.LandSeaIceTowersTransform(
        land_transform=ice_network,
        sea_transform=sea_network,
        sea_ice_transform=ice_network,
        land_sea_mask_transform=context.land_sea_mask,
        sea_ice_value_transform=sea_ice,
        mesh=context.mesh,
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

  def build(self, name: str, context: build_context.BuildContext) -> Feature:
    return self._feature.build(name, context)


def build_features(
    configs: Mapping[str, FeatureSelector], context: build_context.BuildContext
) -> dict[str, Feature]:
  """Builds each named feature once."""
  return {name: c.build(name, context) for name, c in configs.items()}
