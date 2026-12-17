"""Learned tendencies of the prognostic state."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses

from neuralgcm.base import parameterizations
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import random_processes as random_processes_lib
from terrax.core import contexts
from terrax.core import learned_transforms
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import typing

_COMPONENT = 'Learned physics'
_PROGNOSTICS = 'prognostics'
_SURFACE_PRESSURE = 'log_surface_pressure'


class LearnedPhysics(transforms.ContextTransformABC):
  """Tendencies of the prognostics, predicted from features of their context.

  `parameterizations.ModalParameterization` calls its features with the
  prognostics alone, so this computes the features, which read the context,
  and has the parameterization predict tendencies from them.
  """

  def __init__(
      self,
      features_transform: typing.Transform,
      tendencies: parameterizations.ModalParameterization,
      mesh: parallelism.Mesh,
  ):
    """Initializes the learned physics.

    Args:
      features_transform: Maps prognostics, including `time`, and their
        context to the features `tendencies` predicts from.
      tendencies: Predicts tendencies of the prognostics from features.
      mesh: Mesh of the model.
    """
    self.features_transform = features_transform
    self.tendencies = tendencies
    self.mesh = mesh

  def call_with_inputs(self, inputs: contexts.Inputs) -> contexts.Inputs:
    # The sharding constraints are those `ModalParameterization` applies when
    # it computes the features itself.
    fields = self.mesh.with_sharding_constraint(inputs.fields, 'vertical')
    features = contexts.call_with_context(
        self.features_transform, fields, inputs.context
    )
    features = self.mesh.with_sharding_constraint(
        features, ('horizontal', 'vertical')
    )
    tendencies = self.tendencies.tendencies_from_features(features, fields)
    return contexts.Inputs(tendencies, inputs.context)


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

  def build_randomness(
      self, parts: features_lib.FeatureParts
  ) -> dict[str, random_processes_lib.RandomProcess]:
    """Builds the random processes only learned physics reads, by name."""
    return features_lib.build_randomness(self.randomness, parts)

  def build(
      self,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
      randomness: Mapping[str, random_processes_lib.RandomProcess],
  ) -> LearnedPhysics:
    """Builds the learned physics.

    Args:
      features: Features of the model, by name.
      parts: Parts that the features of the model are built from.
      randomness: Random processes of `build_randomness`, whose samples the
        physics step passes in the context of the prognostics.

    Returns:
      Learned physics mapping prognostics to their tendencies.
    """
    selected = features_lib.component_features(
        component=_COMPONENT,
        features=features,
        names=self.features,
        randomness=randomness,
        shared_randomness=self.shared_randomness,
        parts=parts,
    )
    state_shapes = features_lib.input_shapes(parts.state_shapes, selected)
    raw_features = transforms.Merge(
        {k: f.transform for k, f in selected.items()}
        | {_PROGNOSTICS: parts.prognostics}
    )
    feature_shapes = raw_features.output_shapes_with_inputs(state_shapes)
    levels = parts.grids.levels
    norm = features_lib.stream_norm(
        feature_shapes,
        independent_axes=(levels,),
        skip=features_lib.normalized_keys(selected, state_shapes),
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
    features_transform = transforms.Sequential([
        raw_features,
        norm,
        transforms.TanhClip(self.input_clip),
    ])
    network = learned_transforms.ForwardTowerTransform.build_using_factories(
        input_shapes=contexts.output_shapes_with_context(
            features_transform, state_shapes.fields, state_shapes.context
        ),
        target_split_axes=parameterizations.div_curl_target_split_axes(
            levels=levels,
            volume_field_names=features_lib.volume_variables(parts.tracers),
            surface_field_names=(_SURFACE_PRESSURE,),
        ),
        tower_factory=self.network.column_network_factory(),
        concat_dims=features_lib.concat_dims(feature_shapes),
        feature_sharding_schema='horizontal',
        result_sharding_schema='vertical',
        mesh=parts.mesh,
        rngs=parts.rngs,
    )
    tendencies = parameterizations.ModalParameterization(
        ylm_map=ylm_map,
        nodal_tendency_transform=network,
        modal_filter=modal_filter,
        tendency_transform=model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.tendency_scales),
            tendency_variables,
            levels,
        ),
        mesh=parts.mesh,
    )
    return LearnedPhysics(features_transform, tendencies, parts.mesh)
