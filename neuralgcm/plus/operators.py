"""Learned observation operators, configured by type name."""

from __future__ import annotations

import abc
from collections.abc import Mapping
import dataclasses
from typing import Any

import coordax as cx
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import registry
from neuralgcm.plus import shared_values as shared_values_lib
from terrax.atmosphere import observation_operators as atm_observations
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing

_PROGNOSTICS = 'prognostics'


class OperatorConfig(abc.ABC):
  """Configuration of an observation operator of nondimensional prognostics."""

  @abc.abstractmethod
  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      context: features_lib.FeatureContext,
  ) -> typing.ObservationOperator:
    """Builds the operator, keyed by `name` in the model."""


OPERATORS: registry.Registry[OperatorConfig] = registry.Registry('Operator')


def _check_inputs(config, component: str) -> None:
  features_lib.check_input_names(
      component,
      config.features,
      config.randomness,
      config.shared_randomness,
      reserved=(_PROGNOSTICS,),
  )


def _column_network(
    config,
    component: str,
    features: dict[str, features_lib.Feature],
    context: features_lib.FeatureContext,
    target_split_axes: dict[str, cx.Coordinate],
):
  """Column network from normalized prognostics and features to unit outputs."""
  selected = features_lib.component_features(
      component=component,
      features=features,
      names=config.features,
      randomness=config.randomness,
      shared_randomness=config.shared_randomness,
      context=context,
  )
  state_shapes = context.state_shapes
  return features_lib.normalized_column_network(
      input_shapes=state_shapes,
      raw_features=transforms.Merge(
          {k: f.transform for k, f in selected.items()}
          | {_PROGNOSTICS: context.prognostics}
      ),
      target_split_axes=target_split_axes,
      network_factory=config.network.column_network_factory(),
      mesh=context.mesh,
      rngs=context.rngs,
      skip_normalization=features_lib.normalized_keys(selected, state_shapes),
      independent_axes=(context.grids.levels,),
      post_norm_transforms=(transforms.TanhClip(config.input_clip),),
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
    _check_inputs(self, 'Pressure levels operator')

  def _levels(self) -> coordinates.PressureLevels:
    if self.pressure_levels is None:
      return coordinates.PressureLevels.with_era5_levels()
    return coordinates.PressureLevels(self.pressure_levels)

  def build(self, name, features, context):
    component = f'Operator {name!r}'
    levels = self._levels()
    network = _column_network(
        self,
        component,
        features,
        context,
        target_split_axes={k: levels for k in self.variables},
    )
    correction = transforms.Sequential([
        network,
        model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.correction_scales),
            self.variables,
            levels,
        ),
    ])
    return atm_observations.StandardVariablesObservationOperator(
        ylm_map=context.grids.model,
        orography=context.orography.model,
        levels=levels,
        sim_units=context.sim_units,
        observation_correction=correction,
        below_ground_extrapolation='lapse_rate',
        pressure_interpolation_space='log',
        mesh=context.mesh,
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

  def build(
      self, shared: shared_values_lib.SharedValues
  ) -> shared_values_lib.ConstrainWaterBudget:
    return shared_values_lib.ConstrainWaterBudget(
        shared,
        var_to_constrain=self.constrain,
        precipitation_key=self.precipitation,
        evaporation_key=self.evaporation,
    )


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
    _check_inputs(self, 'Surface operator')
    if self.water_budget is not None and (
        self.water_budget.constrain not in self.variables
    ):
      raise ValueError(
          f'Water budget constrains {self.water_budget.constrain!r}, which'
          f' is not a predicted variable of {self.variables}.'
      )

  def build(self, name, features, context):
    component = f'Operator {name!r}'
    network = _column_network(
        self,
        component,
        features,
        context,
        target_split_axes={k: cx.Scalar() for k in self.variables},
    )
    predict = [
        network,
        model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.stds),
            self.variables,
            context.grids.levels,
            shifts=context.data.scale_table(self.means),
        ),
    ]
    if self.water_budget is not None:
      predict.append(self.water_budget.build(context.shared_values))
    return observation_operators.TransformObservationOperator(
        transforms.Sequential([
            transforms.Sequential(predict),
            transforms.MergeFromSource(transforms.SelectKeys('time')),
        ])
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

  def build(self, name, features, context) -> typing.ObservationOperator:
    return self._operator.build(name, features, context)


def shared_values_operator(
    shared: shared_values_lib.SharedValues, keys
) -> observation_operators.TransformObservationOperator:
  """An operator observing shared values, such as tendency diagnostics."""
  return observation_operators.TransformObservationOperator(
      shared_values_lib.SharedValueFeatures(shared, sorted(keys))
  )
