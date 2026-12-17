"""Learned tendencies of the prognostic state."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools

from neuralgcm.base import parameterizations
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import shared_values as shared_values_lib
from terrax.core import learned_transforms
from terrax.core import transforms

_COMPONENT = 'Learned physics'
_PROGNOSTICS = 'prognostics'
_SURFACE_PRESSURE = 'log_surface_pressure'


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
  ) -> dict[str, shared_values_lib.SharedRandomProcess]:
    """Builds the random processes only learned physics reads, by name."""
    return {
        name: shared_values_lib.SharedRandomProcess(
            config.build_process(parts), parts.grid
        )
        for name, config in self.randomness.items()
    }

  def build(
      self,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
      randomness: Mapping[str, shared_values_lib.SharedRandomProcess],
  ) -> parameterizations.ModalParameterization:
    """Builds the learned physics.

    Args:
      features: Features of the model, by name.
      parts: Parts that the features of the model are built from.
      randomness: Random processes of `build_randomness`, whose samples the
        physics step passes as named values.

    Returns:
      Learned physics mapping prognostics, and the named values its features
      read, to tendencies of the prognostics. It also returns a zero tendency
      for each named value, as for any input it does not predict.
    """
    selected = features_lib.component_features(
        component=_COMPONENT,
        features=features,
        names=self.features,
        randomness={
            name: features_lib.named_randomness_feature(name, process, parts)
            for name, process in randomness.items()
        },
        shared_randomness=self.shared_randomness,
        parts=parts,
    )
    # Named values are read from the inputs, alongside the prognostics.
    state_shapes = features_lib.input_shapes(
        parts.state_shapes, selected, _COMPONENT
    )
    raw_features = transforms.Merge(
        {k: f.transform for k, f in selected.items()}
        | {_PROGNOSTICS: parts.prognostics}
    )
    feature_shapes = raw_features.output_shapes(state_shapes)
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
    return parameterizations.ModalParameterization.build_using_factories(
        input_state_shapes=state_shapes,
        ylm_map=ylm_map,
        levels=levels,
        volume_field_names=features_lib.volume_variables(parts.tracers),
        surface_field_names=(_SURFACE_PRESSURE,),
        features_transform=transforms.Sequential([
            raw_features,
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
