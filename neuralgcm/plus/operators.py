"""Learned observation operators, configured by type name."""

from __future__ import annotations

import abc
from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import Any, final

import coordax as cx
from flax import nnx
import jax.numpy as jnp
from neuralgcm.plus import build_context
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import registry
from terrax.atmosphere import observation_operators as atm_observations
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import spherical_harmonics
from terrax.core import typing
from terrax.core import units

_PROGNOSTICS = 'prognostics'
P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'

State = prognostics_lib.State


def observe_fields(
    fields: Mapping[str, cx.Field], query: typing.Query
) -> dict[str, cx.Field]:
  """Returns the entries of `fields` that `query` asks for."""
  operator = observation_operators.DataObservationOperator(dict(fields))
  return operator.observe({}, query)


class Operator(nnx.Module, abc.ABC):
  """An observation operator of nondimensional prognostics.

  An operator maps a model state to the variables of one dataset, such as
  variables on pressure levels. Operators hold weights and no simulation
  state: the caller slices the forcings they read, samples the random fields
  they read and passes the diagnostics.
  """

  @property
  @abc.abstractmethod
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables the operator reads."""

  @property
  @abc.abstractmethod
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples the operator reads."""

  @abc.abstractmethod
  def observe(
      self,
      prognostics: State,
      forcing_values: forcings_lib.ForcingValues,
      samples: random_fields_lib.Samples,
      diagnostics: State,
      query: typing.Query,
  ) -> dict[str, cx.Field]:
    """Returns the observations that `query` asks for.

    Args:
      prognostics: Nondimensional prognostics, including `time`.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of `random_fields`, by name.
      diagnostics: Nondimensional diagnostic values of the model, by name.
        Those of a model state describe the atmosphere step that ended at
        the prognostics' time.
      query: The query.
    """


@final
class PrognosticsOperator(Operator):
  """An operator that observes prognostics alone."""

  def __init__(self, operator: typing.ObservationOperator):
    """Initializes the operator.

    Args:
      operator: Observes prognostics, without other inputs.
    """
    self.operator = operator

  @property
  def forcing_reads(self):
    return ()

  @property
  def random_fields(self):
    return ()

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    del forcing_values, samples, diagnostics  # Unused.
    return self.operator.observe(prognostics, query)


@final
class DiagnosticsOperator(Operator):
  """An operator that observes diagnostic values of the model."""

  def __init__(self, names: Collection[str]):
    """Initializes the operator.

    Args:
      names: Names of the diagnostic values observed.
    """
    self.names = tuple(sorted(names))

  @property
  def forcing_reads(self):
    return ()

  @property
  def random_fields(self):
    return ()

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    del prognostics, forcing_values, samples  # Unused.
    return observe_fields({k: diagnostics[k] for k in self.names}, query)


@final
class PressureLevelsOperator(Operator):
  """Standard variables on pressure levels, with a learned correction."""

  def __init__(
      self,
      *,
      correction: components_lib.Component,
      correction_scaling: typing.Transform,
      ylm_map: spherical_harmonics.FixedYlmMapping,
      orography: orographies.ModalOrography,
      levels: coordinates.PressureLevels,
      sim_units: units.SimUnits,
      mesh: parallelism.Mesh,
  ):
    """Initializes the operator.

    Args:
      correction: Network of corrections of unit scale on `levels`.
      correction_scaling: Scales the corrections to simulation units.
      ylm_map: Spherical harmonic mapping of the model grid.
      orography: Orography of the model grid.
      levels: Pressure levels observed.
      sim_units: Simulation units.
      mesh: Mesh of the model.
    """
    self.correction = correction
    self.correction_scaling = correction_scaling
    self.ylm_map = ylm_map
    self.orography = orography
    self.levels = levels
    self.sim_units = sim_units
    self.mesh = mesh

  @property
  def forcing_reads(self):
    return self.correction.forcing_reads

  @property
  def random_fields(self):
    return self.correction.random_fields

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    del diagnostics  # Unused.
    # terrax's operator computes the correction from prognostics alone, so it
    # is given the forcing values and samples of this call bound to them.
    correction = components_lib.as_transform(
        lambda inputs: self.correction_scaling(
            self.correction(inputs, forcing_values, samples)
        )
    )
    operator = atm_observations.StandardVariablesObservationOperator(
        ylm_map=self.ylm_map,
        orography=self.orography,
        levels=self.levels,
        sim_units=self.sim_units,
        observation_correction=correction,
        below_ground_extrapolation='lapse_rate',
        pressure_interpolation_space='log',
        mesh=self.mesh,
    )
    return operator.observe(prognostics, query)


@final
@dataclasses.dataclass(frozen=True)
class WaterBudgetConstraint:
  """Makes predicted precipitation and evaporation close the water budget.

  Fluxes are positive downward: precipitation is positive and evaporation
  negative. The model diagnoses their sum, P+E, from the moisture tendencies
  of the latest atmosphere step. The constrained variable is limited to its
  sign and to P+E (precipitation to at least `max(P+E, 0)`, evaporation to at
  most `min(P+E, 0)`), and the other is replaced by the remainder
  `P+E - constrained`, so that both have their sign and sum to P+E.

  Attributes:
    constrain: Name of the constrained variable, that of precipitation or
      of evaporation.
    precipitation: Name of precipitation.
    evaporation: Name of evaporation.
  """

  constrain: str
  precipitation: str
  evaporation: str

  def __call__(self, predicted: State, diagnostics: State) -> State:
    """Returns `predicted` constrained by the diagnosed water budget.

    Args:
      predicted: Predicted variables, including precipitation and
        evaporation.
      diagnostics: Diagnostic values of the model, which must include
        precipitation plus evaporation.
    """
    if P_PLUS_E_KEY not in diagnostics:
      raise ValueError(
          f'The water budget constraint needs diagnostic {P_PLUS_E_KEY!r},'
          ' which a model computes when its water budget is configured,'
          f' got {sorted(diagnostics)}.'
      )
    p_plus_e = diagnostics[P_PLUS_E_KEY]
    # The arithmetic of terrax's ConstrainWaterBudget, which reads P+E from
    # a diagnostic module holding state rather than from an argument.
    if self.constrain == self.precipitation:
      bound = lambda x, a, b: jnp.maximum(x, jnp.maximum(a, b))
      other = self.evaporation
    else:
      bound = lambda x, a, b: jnp.minimum(x, jnp.minimum(a, b))
      other = self.precipitation
    constrained = cx.cmap(bound)(predicted[self.constrain], p_plus_e, 0)
    return predicted | {
        self.constrain: constrained,
        other: p_plus_e - constrained,
    }


@final
class SurfaceOperator(Operator):
  """Learned surface variables, optionally constrained by the water budget."""

  def __init__(
      self,
      *,
      network: components_lib.Component,
      standardization: typing.Transform,
      water_budget_constraint: WaterBudgetConstraint | None,
  ):
    """Initializes the operator.

    Args:
      network: Network of surface variables of unit scale.
      standardization: Maps the network's outputs to simulation units.
      water_budget_constraint: Constraint of precipitation or evaporation by
        the model's precipitation plus evaporation, if any.
    """
    self.network = network
    self.standardization = standardization
    self.water_budget_constraint = water_budget_constraint

  @property
  def forcing_reads(self):
    return self.network.forcing_reads

  @property
  def random_fields(self):
    return self.network.random_fields

  def _predict(self, prognostics, forcing_values, samples, diagnostics):
    predicted = self.standardization(
        self.network(prognostics, forcing_values, samples)
    )
    if self.water_budget_constraint is not None:
      predicted = self.water_budget_constraint(predicted, diagnostics)
    return predicted | {'time': prognostics['time']}

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    predict = components_lib.as_transform(
        lambda inputs: self._predict(
            inputs, forcing_values, samples, diagnostics
        )
    )
    operator = observation_operators.TransformObservationOperator(predict)
    return operator.observe(prognostics, query)


class OperatorConfig(abc.ABC):
  """Configuration of an observation operator of nondimensional prognostics."""

  @property
  @abc.abstractmethod
  def surface_variables(self) -> frozenset[str]:
    """Variables predicted on the model's horizontal grid, without levels.

    Other components may read these from the operator, such as energy fluxes
    read by an energy balance fixer.
    """

  @property
  @abc.abstractmethod
  def random_fields(self) -> list[str]:
    """Names of the model's random fields the operator reads."""

  @property
  @abc.abstractmethod
  def reads_water_budget(self) -> bool:
    """Whether the operator reads the model's precipitation plus evaporation."""

  @abc.abstractmethod
  def feature_names(
      self, name: str, feature_groups: Mapping[str, Sequence[str]]
  ) -> list[str]:
    """Names of the model features the operator reads.

    Args:
      name: Key of the operator in the model, for error messages.
      feature_groups: Names of the features of each of the model's feature
        groups.

    Raises:
      ValueError: If the operator reads a group that is not defined, a
        feature twice or a feature named like its own inputs.
    """

  @abc.abstractmethod
  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      context: build_context.BuildContext,
  ) -> Operator:
    """Builds the operator, keyed by `name` in the model."""


OPERATORS: registry.Registry[OperatorConfig] = registry.Registry('Operator')


def check_operator_variables(
    component: str,
    operator: str,
    variables: Collection[str],
    operator_variables: Mapping[str, frozenset[str]],
) -> None:
  """Raises if `operator` is not configured or does not predict `variables`.

  Args:
    component: Description of the reading component used in errors.
    operator: Key of the operator read.
    variables: Variables read from the operator on the model's horizontal
      grid.
    operator_variables: Variables each configured operator predicts on the
      model's horizontal grid, by operator key, see
      `OperatorConfig.surface_variables`.
  """
  if operator not in operator_variables:
    raise ValueError(
        f'{component} reads operator {operator!r}, which is not configured;'
        f' operators: {sorted(operator_variables)}.'
    )
  predicted = operator_variables[operator]
  if missing := sorted(set(variables) - predicted):
    raise ValueError(
        f'{component} reads {missing} from operator {operator!r}, which'
        f' predicts {sorted(predicted)} on the horizontal grid.'
    )


def _column_network(
    *,
    component: str,
    network: networks.NetworkSelector,
    config: components_lib.ComponentFeaturesConfig,
    features: dict[str, features_lib.Feature],
    context: build_context.BuildContext,
    target_split_axes: dict[str, cx.Coordinate],
) -> components_lib.ColumnNetwork:
  """Column network from normalized prognostics and features to unit outputs."""
  component_features = components_lib.component_features(
      component=component,
      config=config,
      features=features,
      context=context,
      own_key=_PROGNOSTICS,
      own_inputs=context.prognostics,
      reads_state=True,
  )
  return components_lib.column_network(
      features=component_features,
      input_shapes=context.state_shapes,
      target_split_axes=target_split_axes,
      network_factory=network.column_network_factory(),
      mesh=context.mesh,
      rngs=context.rngs,
      independent_axes=(context.grids.levels,),
      input_clip=config.input_clip,
      out_transform=None,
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
    features: Model features and random fields read besides the
      prognostics.
  """

  network: networks.NetworkSelector
  variables: list[str]
  correction_scales: str
  pressure_levels: list[float] | None = None
  features: components_lib.ComponentFeaturesConfig = dataclasses.field(
      default_factory=components_lib.ComponentFeaturesConfig
  )

  def __post_init__(self):
    self.features.check_reserved('Pressure levels operator', (_PROGNOSTICS,))

  @property
  def reads_water_budget(self) -> bool:
    return False

  @property
  def surface_variables(self) -> frozenset[str]:
    return frozenset()  # Every variable is on pressure levels.

  @property
  def random_fields(self) -> list[str]:
    return self.features.random_fields

  def feature_names(self, name, feature_groups):
    return self.features.feature_names(
        f'Operator {name!r}', feature_groups, (_PROGNOSTICS,)
    )

  def _levels(self) -> coordinates.PressureLevels:
    if self.pressure_levels is None:
      return coordinates.PressureLevels.with_era5_levels()
    return coordinates.PressureLevels(self.pressure_levels)

  def build(self, name, features, context):
    levels = self._levels()
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        config=self.features,
        features=features,
        context=context,
        target_split_axes={k: levels for k in self.variables},
    )
    return PressureLevelsOperator(
        correction=network,
        correction_scaling=model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.correction_scales),
            self.variables,
            levels,
        ),
        ylm_map=context.grids.model,
        orography=context.orography.model,
        levels=levels,
        sim_units=context.sim_units,
        mesh=context.mesh,
    )


@dataclasses.dataclass
class WaterBudgetConstraintConfig:
  """Constraint of predicted precipitation or evaporation by the water budget.

  Fluxes are positive downward: precipitation is positive and evaporation
  negative. The constrained variable is limited to its sign and to the
  model's precipitation plus evaporation, and the other is replaced by the
  remainder, so the two sum to the model's precipitation plus evaporation.
  Requires the model's `water_budget` to be configured.

  Parameters:
    constrain: Name of the constrained variable: the value of
      `precipitation` or of `evaporation`.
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

  def build(self) -> WaterBudgetConstraint:
    return WaterBudgetConstraint(
        constrain=self.constrain,
        precipitation=self.precipitation,
        evaporation=self.evaporation,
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
    water_budget_constraint: Constraint of precipitation or evaporation by
      the model's precipitation plus evaporation, if any.
    features: Model features and random fields read besides the
      prognostics.
  """

  network: networks.NetworkSelector
  variables: list[str]
  means: str
  stds: str
  water_budget_constraint: WaterBudgetConstraintConfig | None = None
  features: components_lib.ComponentFeaturesConfig = dataclasses.field(
      default_factory=components_lib.ComponentFeaturesConfig
  )

  def __post_init__(self):
    self.features.check_reserved('Surface operator', (_PROGNOSTICS,))
    constraint = self.water_budget_constraint
    if constraint is not None and constraint.constrain not in self.variables:
      raise ValueError(
          f'Water budget constrains {constraint.constrain!r}, which'
          f' is not a predicted variable of {self.variables}.'
      )

  @property
  def reads_water_budget(self) -> bool:
    return self.water_budget_constraint is not None

  @property
  def surface_variables(self) -> frozenset[str]:
    variables = set(self.variables)
    if (constraint := self.water_budget_constraint) is not None:
      # The variable not constrained is the remainder of the water budget.
      variables |= {constraint.precipitation, constraint.evaporation}
    return frozenset(variables)

  @property
  def random_fields(self) -> list[str]:
    return self.features.random_fields

  def feature_names(self, name, feature_groups):
    return self.features.feature_names(
        f'Operator {name!r}', feature_groups, (_PROGNOSTICS,)
    )

  def build(self, name, features, context):
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        config=self.features,
        features=features,
        context=context,
        target_split_axes={k: cx.Scalar() for k in self.variables},
    )
    return SurfaceOperator(
        network=network,
        standardization=model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.stds),
            self.variables,
            context.grids.levels,
            shifts=context.data.scale_table(self.means),
        ),
        water_budget_constraint=(
            None
            if self.water_budget_constraint is None
            else self.water_budget_constraint.build()
        ),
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

  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      context: build_context.BuildContext,
  ) -> Operator:
    return self._operator.build(name, features, context)
