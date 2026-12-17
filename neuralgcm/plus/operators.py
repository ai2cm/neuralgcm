"""Learned observation operators, configured by type name."""

from __future__ import annotations

import abc
from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import Any

import coordax as cx
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import registry
from neuralgcm.plus import shared_values as shared_values_lib
from neuralgcm.plus.terrax_pending import observation_operators as pending_observation_operators
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing

_PROGNOSTICS = 'prognostics'
# Name of the value of the `precipitation_plus_evaporation` tendency
# diagnostic, see `tendency_diagnostics`.
P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'


class OperatorConfig(abc.ABC):
  """Configuration of an observation operator of nondimensional prognostics."""

  @abc.abstractmethod
  def build_randomness(
      self, parts: features_lib.FeatureParts
  ) -> dict[str, shared_values_lib.SharedRandomProcess]:
    """Builds the random processes only this operator reads, by name."""

  @abc.abstractmethod
  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
      randomness: Mapping[str, shared_values_lib.SharedRandomProcess],
  ) -> observation_operators.ObservationOperatorABC:
    """Builds the operator, keyed by `name` in the model.

    Args:
      name: Key of the operator in the model.
      features: Features of the model, by name.
      parts: Parts that the features of the model are built from.
      randomness: Random processes of `build_randomness`, whose samples the
        model passes as named values.

    Returns:
      The operator, which holds no state and reads named values from its
      inputs.
    """


OPERATORS: registry.Registry[OperatorConfig] = registry.Registry('Operator')


def _column_network(
    *,
    component: str,
    network: networks.NetworkSelector,
    feature_names: Sequence[str],
    randomness: Mapping[str, shared_values_lib.SharedRandomProcess],
    shared_randomness: Sequence[str],
    input_clip: float,
    features: dict[str, features_lib.Feature],
    parts: features_lib.FeatureParts,
    target_split_axes: dict[str, cx.Coordinate],
) -> typing.Transform:
  """Column network from normalized prognostics and features to unit outputs."""
  selected = features_lib.component_features(
      component=component,
      features=features,
      names=feature_names,
      randomness=randomness,
      shared_randomness=shared_randomness,
      parts=parts,
  )
  state_shapes = features_lib.input_shapes(
      parts.state_shapes, selected, component
  )
  return features_lib.normalized_column_network(
      input_shapes=state_shapes,
      raw_features=transforms.Merge(
          {k: f.transform for k, f in selected.items()}
          | {_PROGNOSTICS: parts.prognostics}
      ),
      target_split_axes=target_split_axes,
      network_factory=network.column_network_factory(),
      mesh=parts.mesh,
      rngs=parts.rngs,
      skip_normalization=features_lib.normalized_keys(selected, state_shapes),
      independent_axes=(parts.grids.levels,),
      post_norm_transforms=(transforms.TanhClip(input_clip),),
      result_sharding_schema='horizontal',
  )


@OPERATORS.register('pressure_levels')
@dataclasses.dataclass
class PressureLevelsOperatorConfig(OperatorConfig):
  """Standard variables on pressure levels, with a learned correction.

  Variables are interpolated from model levels to pressure levels, in log
  pressure and extrapolated below ground with a standard lapse rate. A
  network maps normalized features of each column to corrections of unit
  scale on pressure levels, scaled by a scale table and added to the
  interpolated variables.

  Parameters:
    network: Network of each column.
    variables: Variables corrected.
    correction_scales: Name of the model data scale table giving the scale of
      each corrected variable.
    pressure_levels: Pressure levels in hPa of the corrections. If None, the
      37 ERA5 pressure levels.
    features: Names of model features read besides the prognostics.
    randomness: Random fields only this component reads, as features named
      by the keys.
    shared_randomness: Names of random processes shared with other
      components, read as features.
    input_clip: Normalized features are clipped smoothly to this magnitude.
  """

  network: networks.NetworkSelector
  variables: list[str]
  correction_scales: str
  pressure_levels: list[float] | None = None
  features: list[str] = dataclasses.field(default_factory=list)
  randomness: dict[str, features_lib.RandomFieldConfig] = dataclasses.field(
      default_factory=dict
  )
  shared_randomness: list[str] = dataclasses.field(default_factory=list)
  input_clip: float = 15.0

  def __post_init__(self):
    features_lib.check_input_names(
        'Pressure levels operator',
        self.features,
        self.randomness,
        self.shared_randomness,
        reserved=(_PROGNOSTICS,),
    )

  def _levels(self) -> coordinates.PressureLevels:
    if self.pressure_levels is None:
      return coordinates.PressureLevels.with_era5_levels()
    return coordinates.PressureLevels(self.pressure_levels)

  def build_randomness(self, parts):
    return features_lib.build_randomness(self.randomness, parts)

  def build(self, name, features, parts, randomness):
    levels = self._levels()
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        feature_names=self.features,
        randomness=randomness,
        shared_randomness=self.shared_randomness,
        input_clip=self.input_clip,
        features=features,
        parts=parts,
        target_split_axes={k: levels for k in self.variables},
    )
    correction = transforms.Sequential([
        network,
        model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.correction_scales),
            self.variables,
            levels,
        ),
    ])
    return pending_observation_operators.StandardVariablesObservationOperator(
        ylm_map=parts.grids.model,
        orography=parts.orography.model,
        levels=levels,
        sim_units=parts.sim_units,
        observation_correction=correction,
        below_ground_extrapolation='lapse_rate',
        pressure_interpolation_space='log',
        mesh=parts.mesh,
        # Named values in the inputs are read by the correction only.
        state_keys=parts.state_variables,
    )


@dataclasses.dataclass
class WaterBudgetConfig:
  """Constraint of predicted precipitation or evaporation by the water budget.

  The constrained variable is limited to its sign (precipitation positive,
  evaporation negative) and to the model's precipitation plus evaporation,
  and the other is diagnosed as the remainder. Requires a
  `precipitation_plus_evaporation` tendency diagnostic.

  Parameters:
    constrain: The constrained variable, either `precipitation` or
      `evaporation`.
    precipitation: Name of precipitation.
    evaporation: Name of evaporation.
  """

  constrain: str
  precipitation: str = 'precipitation'
  evaporation: str = 'mean_evaporation_rate'

  def __post_init__(self):
    if self.constrain not in (self.precipitation, self.evaporation):
      raise ValueError(
          f'Water budget constrains {self.constrain!r}, which is neither'
          f' precipitation {self.precipitation!r} nor evaporation'
          f' {self.evaporation!r}.'
      )

  def build(self) -> list[typing.Transform]:
    """Builds transforms constraining predictions in a `Sequential`.

    Returns:
      Transforms to append to a `Sequential` whose outputs so far are the
      predictions: the first reads precipitation plus evaporation from the
      inputs of the `Sequential`, and the second constrains the predictions
      with it.
    """
    return [
        transforms.MergeFromSource(
            shared_values_lib.SharedValueFeatures([P_PLUS_E_KEY])
        ),
        shared_values_lib.ConstrainWaterBudget(
            var_to_constrain=self.constrain,
            precipitation_key=self.precipitation,
            evaporation_key=self.evaporation,
            p_plus_e_key=P_PLUS_E_KEY,
        ),
    ]


@OPERATORS.register('surface')
@dataclasses.dataclass
class SurfaceOperatorConfig(OperatorConfig):
  """Learned surface variables.

  A network maps normalized features of each column to surface variables of
  unit scale, standardized by mean and scale tables.

  Parameters:
    network: Network of each column.
    variables: Variables predicted.
    means: Name of the model data scale table of variable means.
    stds: Name of the model data scale table of variable standard deviations.
    water_budget: Constraint of precipitation or evaporation, if any.
    features: Names of model features read besides the prognostics.
    randomness: Random fields only this component reads, as features named
      by the keys.
    shared_randomness: Names of random processes shared with other
      components, read as features.
    input_clip: Normalized features are clipped smoothly to this magnitude.
  """

  network: networks.NetworkSelector
  variables: list[str]
  means: str
  stds: str
  water_budget: WaterBudgetConfig | None = None
  features: list[str] = dataclasses.field(default_factory=list)
  randomness: dict[str, features_lib.RandomFieldConfig] = dataclasses.field(
      default_factory=dict
  )
  shared_randomness: list[str] = dataclasses.field(default_factory=list)
  input_clip: float = 15.0

  def __post_init__(self):
    features_lib.check_input_names(
        'Surface operator',
        self.features,
        self.randomness,
        self.shared_randomness,
        reserved=(_PROGNOSTICS,),
    )
    if self.water_budget is not None and (
        self.water_budget.constrain not in self.variables
    ):
      raise ValueError(
          f'Water budget constrains {self.water_budget.constrain!r}, which'
          f' is not a predicted variable of {self.variables}.'
      )

  def build_randomness(self, parts):
    return features_lib.build_randomness(self.randomness, parts)

  def build(self, name, features, parts, randomness):
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        feature_names=self.features,
        randomness=randomness,
        shared_randomness=self.shared_randomness,
        input_clip=self.input_clip,
        features=features,
        parts=parts,
        target_split_axes={k: cx.Scalar() for k in self.variables},
    )
    predict = [
        network,
        model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.stds),
            self.variables,
            parts.grids.levels,
            shifts=parts.data.scale_table(self.means),
        ),
    ]
    # The network stays at the same path with or without a water budget.
    stages: list[typing.Transform] = [transforms.Sequential(predict)]
    if self.water_budget is not None:
      stages += self.water_budget.build()
    return observation_operators.TransformObservationOperator(
        transforms.Sequential(
            [*stages, transforms.MergeFromSource(transforms.SelectKeys('time'))]
        )
    )


@dataclasses.dataclass
class OperatorSelector:
  """An observation operator chosen by type name.

  Parameters:
    type: Registered operator type, e.g. `surface`.
    config: Parameters of the operator type.
  """

  type: str
  config: Mapping[str, Any] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    self._operator = OPERATORS.from_dict(self.type, self.config)

  @property
  def operator(self) -> OperatorConfig:
    """The configuration of the selected operator type."""
    return self._operator

  def build_randomness(
      self, parts: features_lib.FeatureParts
  ) -> dict[str, shared_values_lib.SharedRandomProcess]:
    return self._operator.build_randomness(parts)

  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
      randomness: Mapping[str, shared_values_lib.SharedRandomProcess],
  ) -> observation_operators.ObservationOperatorABC:
    return self._operator.build(name, features, parts, randomness)


def shared_values_operator(
    keys: Collection[str],
) -> observation_operators.TransformObservationOperator:
  """An operator observing shared values, such as tendency diagnostics."""
  return observation_operators.TransformObservationOperator(
      shared_values_lib.SharedValueFeatures(sorted(keys))
  )
