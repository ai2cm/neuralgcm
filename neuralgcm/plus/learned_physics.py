"""Learned tendencies of the prognostic state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import functools
from typing import final

from flax import nnx
from neuralgcm.base import parameterizations
from neuralgcm.plus import build_context
from neuralgcm.plus import column_networks
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from terrax.core import learned_transforms
from terrax.core import transforms

COMPONENT = 'Learned physics'
_PROGNOSTICS = 'prognostics'
_SURFACE_PRESSURE = prognostics_lib.SURFACE_PRESSURE

State = prognostics_lib.State


@final
class LearnedPhysics(nnx.Module):
  """Maps prognostics to their tendencies with a network of each column.

  The tendencies are those of the subgrid-scale processes the dynamical core
  does not resolve. They are evaluated from the prognostics at one time and
  the dynamical core holds them fixed over the following physics timestep.
  """

  def __init__(
      self,
      features: components_lib.ComponentFeatures,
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
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the features read."""
    return self.features.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the features read."""
    return self.features.random_fields

  def __call__(
      self,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
  ) -> State:
    """Returns nondimensional tendencies of every prognostic but `time`.

    Args:
      prognostics: Nondimensional prognostics, including `time`.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of `random_fields`, by name.
    """
    normalize = self.parameterization.features_transform
    assert normalize is not None  # Set by `LearnedPhysicsConfig.build`.
    # The parameterization computes features from prognostics alone, so it
    # is given the forcing values and samples of this call bound to them.
    features = components_lib.as_transform(
        lambda inputs: normalize(self.features(inputs, forcing_values, samples))
    )
    parameterization = dataclasses.replace(
        self.parameterization, features_transform=features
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
    features: Model features and random fields read besides the
      prognostics.
    filter: Spectral filter of tendencies, if any.
  """

  network: networks.NetworkSelector
  tendency_scales: str
  features: components_lib.ComponentFeaturesConfig = dataclasses.field(
      default_factory=components_lib.ComponentFeaturesConfig
  )
  filter: dycore_lib.ModalFilterConfig | None = None

  def __post_init__(self):
    self.features.check_reserved(COMPONENT, (_PROGNOSTICS,))

  def feature_names(
      self, feature_groups: Mapping[str, Sequence[str]]
  ) -> list[str]:
    """Names of the model features read.

    Args:
      feature_groups: Names of the features of each of the model's feature
        groups.

    Raises:
      ValueError: If a group read is not defined, a feature is read twice or
        a feature has the name of the component's own inputs.
    """
    return self.features.feature_names(
        COMPONENT, feature_groups, (_PROGNOSTICS,)
    )

  def build(
      self,
      features: dict[str, features_lib.Feature],
      context: build_context.BuildContext,
  ) -> LearnedPhysics:
    """Builds the learned physics.

    Args:
      features: Features of the model, by name.
      context: What the model's components are built from.

    Returns:
      Learned physics mapping prognostics to their tendencies.
    """
    component_features = components_lib.component_features(
        component=COMPONENT,
        config=self.features,
        features=features,
        context=context,
        own_key=_PROGNOSTICS,
        own_inputs=context.prognostics,
        reads_state=True,
    )
    state_shapes = context.state_shapes
    feature_shapes = component_features.output_shapes(state_shapes)
    levels = context.grids.levels
    norm = column_networks.stream_norm(
        feature_shapes,
        independent_axes=(levels,),
        skip=component_features.normalized_keys(state_shapes),
    )
    ylm_map = context.grids.model
    tendency_variables = (
        'u_component_of_wind',
        'v_component_of_wind',
        'temperature',
        *context.tracers,
        _SURFACE_PRESSURE,
    )
    modal_filter = None
    if self.filter is not None:
      modal_filter = self.filter.build(
          ylm_map, context.physics_timestep, context.sim_units
      )
    build = parameterizations.ModalParameterization.build_using_factories
    parameterization = build(
        # The shapes of the fields that `features_transform` reads.
        input_state_shapes=feature_shapes,
        ylm_map=ylm_map,
        levels=levels,
        volume_field_names=prognostics_lib.volume_variables(context.tracers),
        surface_field_names=(_SURFACE_PRESSURE,),
        features_transform=transforms.Sequential([
            norm,
            transforms.TanhClip(self.features.input_clip),
        ]),
        transform_factory=functools.partial(
            learned_transforms.ForwardTowerTransform.build_using_factories,
            tower_factory=self.network.column_network_factory(),
            concat_dims=column_networks.concat_dims(feature_shapes),
            feature_sharding_schema='horizontal',
            result_sharding_schema='vertical',
            mesh=context.mesh,
        ),
        tendency_transform=model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.tendency_scales),
            tendency_variables,
            levels,
        ),
        modal_filter=modal_filter,
        rngs=context.rngs,
        mesh=context.mesh,
    )
    return LearnedPhysics(component_features, parameterization)
