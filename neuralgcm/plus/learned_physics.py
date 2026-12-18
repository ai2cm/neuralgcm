"""Learned tendencies of the prognostic state."""

from __future__ import annotations

from collections.abc import Collection
import dataclasses
import functools
from typing import final

from flax import nnx
from neuralgcm.base import parameterizations
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from terrax.core import learned_transforms
from terrax.core import transforms

_COMPONENT = 'Learned physics'
_PROGNOSTICS = 'prognostics'
_SURFACE_PRESSURE = 'log_surface_pressure'

State = features_lib.State


@final
class LearnedPhysics(nnx.Module):
  """Maps prognostics to their tendencies with a network of each column."""

  def __init__(
      self,
      features: features_lib.ComponentFeatures,
      parameterization: parameterizations.ModalParameterization,
  ):
    """Initializes the learned physics.

    Args:
      features: The features the network reads.
      parameterization: Maps the fields of `features` to modal tendencies, as
        its `features_transform` reads them in place of prognostics.
    """
    self.features = features
    self.parameterization = parameterization

  @property
  def forcing_reads(self) -> tuple[features_lib.ForcingRead, ...]:
    """The forcing variables the features read."""
    return self.features.forcing_reads

  @property
  def randomness(self) -> dict[str, features_lib.RandomField]:
    """The random fields only this component reads, by feature name."""
    return self.features.randomness

  def __call__(
      self,
      prognostics: State,
      forcing_values: features_lib.ForcingValues,
      samples: features_lib.Samples,
  ) -> State:
    """Returns nondimensional tendencies of every prognostic but `time`.

    Args:
      prognostics: Nondimensional prognostics, including `time`.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of `randomness` and of shared random fields.
    """
    normalize = self.parameterization.features_transform
    assert normalize is not None  # Set by `LearnedPhysicsConfig.build`.
    # The parameterization computes features from prognostics alone, so it
    # is given the forcing values and samples of this call bound to them.
    features = lambda inputs: normalize(
        self.features(inputs, forcing_values, samples)
    )
    parameterization = dataclasses.replace(
        self.parameterization,
        # The parameterization only calls its features transform here, so a
        # plain function suffices for its `Transform` type.
        features_transform=features,  # pyrefly: ignore[bad-argument-type]
    )
    return parameterization(prognostics)


@dataclasses.dataclass
class LearnedPhysicsConfig:
  """Configuration of learned tendencies of the prognostic state.

  A network maps normalized features of each column to tendencies of unit
  scale, which are scaled to physical values by a scale table, converted to
  spectral space and optionally filtered. Wind tendencies are predicted as
  winds and converted to divergence and vorticity tendencies.

  Parameters:
    network: Network of each column.
    tendency_scales: Name of the model data scale table giving the scale of
      each tendency: winds, temperature, tracers and log surface pressure.
    features: Names of model features read besides the prognostics.
    randomness: Random fields only this component reads, as features named
      by the keys.
    shared_randomness: Names of random processes shared with other
      components, read as features.
    filter: Spectral filter of tendencies, if any.
    input_clip: Normalized features are clipped smoothly to this magnitude.
  """

  network: networks.NetworkSelector
  tendency_scales: str
  features: list[str] = dataclasses.field(default_factory=list)
  randomness: dict[str, features_lib.RandomFieldConfig] = dataclasses.field(
      default_factory=dict
  )
  shared_randomness: list[str] = dataclasses.field(default_factory=list)
  filter: dycore_lib.ModalFilterConfig | None = None
  input_clip: float = 15.0

  def __post_init__(self):
    features_lib.check_input_names(
        _COMPONENT,
        self.features,
        self.randomness,
        self.shared_randomness,
        reserved=(_PROGNOSTICS,),
    )

  def check_shared_randomness(self, available: Collection[str]) -> None:
    """Raises if learned physics reads shared fields not in `available`."""
    features_lib.check_shared_randomness(
        _COMPONENT, self.shared_randomness, available
    )

  def build(
      self,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
  ) -> LearnedPhysics:
    """Builds the learned physics.

    Args:
      features: Features of the model, by name.
      parts: Parts that the features of the model are built from.

    Returns:
      Learned physics mapping prognostics to their tendencies.
    """
    component_features = features_lib.component_features(
        component=_COMPONENT,
        features=features,
        names=self.features,
        randomness=self.randomness,
        shared_randomness=self.shared_randomness,
        parts=parts,
        own_key=_PROGNOSTICS,
        own_inputs=parts.prognostics,
        reads_state=True,
    )
    state_shapes = parts.state_shapes
    feature_shapes = component_features.output_shapes(state_shapes)
    levels = parts.grids.levels
    norm = features_lib.stream_norm(
        feature_shapes,
        independent_axes=(levels,),
        skip=component_features.normalized_keys(state_shapes),
    )
    ylm_map = parts.grids.model
    tendency_variables = (
        'u_component_of_wind',
        'v_component_of_wind',
        'temperature',
        *parts.tracers,
        _SURFACE_PRESSURE,
    )
    modal_filter = None
    if self.filter is not None:
      modal_filter = self.filter.build(
          ylm_map, parts.physics_timestep, parts.sim_units
      )
    build = parameterizations.ModalParameterization.build_using_factories
    parameterization = build(
        # The shapes of the fields that `features_transform` reads.
        input_state_shapes=feature_shapes,
        ylm_map=ylm_map,
        levels=levels,
        volume_field_names=features_lib.volume_variables(parts.tracers),
        surface_field_names=(_SURFACE_PRESSURE,),
        features_transform=transforms.Sequential([
            norm,
            transforms.TanhClip(self.input_clip),
        ]),
        transform_factory=functools.partial(
            learned_transforms.ForwardTowerTransform.build_using_factories,
            tower_factory=self.network.column_network_factory(),
            concat_dims=features_lib.concat_dims(feature_shapes),
            feature_sharding_schema='horizontal',
            result_sharding_schema='vertical',
            mesh=parts.mesh,
        ),
        tendency_transform=model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.tendency_scales),
            tendency_variables,
            levels,
        ),
        modal_filter=modal_filter,
        rngs=parts.rngs,
        mesh=parts.mesh,
    )
    return LearnedPhysics(component_features, parameterization)
