"""Learned observation operators, configured by type name."""

from __future__ import annotations

import abc
from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import Any, final

import coordax as cx
from flax import nnx
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import registry
from terrax.atmosphere import observation_operators as atm_observations
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import observation_operators
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import spherical_harmonics
from terrax.core import typing
from terrax.core import units

_PROGNOSTICS = 'prognostics'
P_PLUS_E_KEY = 'precipitation_plus_evaporation_rate'

State = features_lib.State


class Operator(nnx.Module, abc.ABC):
  """An observation operator of nondimensional prognostics.

  Operators hold weights and no simulation state: the caller slices the
  forcings they read, samples their random fields and passes the diagnostics.
  """

  @property
  @abc.abstractmethod
  def forcing_reads(self) -> tuple[features_lib.ForcingRead, ...]:
    """The forcing variables the operator reads."""

  @property
  @abc.abstractmethod
  def randomness(self) -> dict[str, features_lib.RandomField]:
    """The random fields only this operator reads, by feature name."""

  @abc.abstractmethod
  def observe(
      self,
      prognostics: State,
      forcing_values: features_lib.ForcingValues,
      samples: features_lib.Samples,
      diagnostics: State,
      query: typing.Query,
  ) -> dict[str, cx.Field]:
    """Returns the observations that `query` asks for.

    Args:
      prognostics: Nondimensional prognostics, including `time`.
      forcing_values: Variables of `forcing_reads` at the prognostics' time.
      samples: Samples of `randomness` and of shared random fields.
      diagnostics: Nondimensional diagnostic values of the model, by name.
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
  def randomness(self):
    return {}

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
  def randomness(self):
    return {}

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    del prognostics, forcing_values, samples  # Unused.
    values = {k: diagnostics[k] for k in self.names}
    operator = observation_operators.DataObservationOperator(values)
    return operator.observe({}, query)


@final
class PressureLevelsOperator(Operator):
  """Standard variables on pressure levels, with a learned correction."""

  def __init__(
      self,
      *,
      correction: features_lib.Component,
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
  def randomness(self):
    return self.correction.randomness

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    del diagnostics  # Unused.
    # terrax's operator computes the correction from prognostics alone, so it
    # is given the forcing values and samples of this call bound to them.
    correction = lambda inputs: self.correction_scaling(
        self.correction(inputs, forcing_values, samples)
    )
    operator = atm_observations.StandardVariablesObservationOperator(
        ylm_map=self.ylm_map,
        orography=self.orography,
        levels=self.levels,
        sim_units=self.sim_units,
        # `observe` only calls the correction, so a plain function suffices
        # for its `Transform` type.
        observation_correction=correction,  # pyrefly: ignore[bad-argument-type]
        below_ground_extrapolation='lapse_rate',
        pressure_interpolation_space='log',
        mesh=self.mesh,
    )
    return operator.observe(prognostics, query)


class _DiagnosticValues:
  """Gives diagnostic values the caller holds to a terrax transform."""

  def __init__(self, values: State):
    self._values = values

  def diagnostic_values(self) -> State:
    return self._values


@final
@dataclasses.dataclass(frozen=True)
class WaterBudgetConstraint:
  """Constrains precipitation or evaporation by the water budget.

  The constrained variable is limited to its sign (precipitation positive,
  evaporation negative) and to the model's precipitation plus evaporation,
  and the other is diagnosed as the remainder.

  Attributes:
    constrain: Name of the constrained variable, `precipitation` or
      `evaporation`.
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
    constrain = atm_transforms.ConstrainWaterBudget(
        # Annotated as a diagnostic module, of which only
        # `diagnostic_values` is called.
        _DiagnosticValues(diagnostics),  # pyrefly: ignore[bad-argument-type]
        var_to_constrain=self.constrain,
        precipitation_key=self.precipitation,
        evaporation_key=self.evaporation,
        p_plus_e_key=P_PLUS_E_KEY,
    )
    return constrain(predicted)


@final
class SurfaceOperator(Operator):
  """Learned surface variables, optionally constrained by the water budget."""

  def __init__(
      self,
      *,
      network: features_lib.Component,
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
  def randomness(self):
    return self.network.randomness

  def _predict(self, prognostics, forcing_values, samples, diagnostics):
    predicted = self.standardization(
        self.network(prognostics, forcing_values, samples)
    )
    if self.water_budget_constraint is not None:
      predicted = self.water_budget_constraint(predicted, diagnostics)
    return predicted | {'time': prognostics['time']}

  def observe(self, prognostics, forcing_values, samples, diagnostics, query):
    predict = lambda inputs: self._predict(
        inputs, forcing_values, samples, diagnostics
    )
    # `observe` only calls the transform, so a plain function suffices for
    # its `Transform` type.
    operator = observation_operators.TransformObservationOperator(
        predict  # pyrefly: ignore[bad-argument-type]
    )
    return operator.observe(prognostics, query)


class OperatorConfig(abc.ABC):
  """Configuration of an observation operator of nondimensional prognostics."""

  @property
  @abc.abstractmethod
  def has_own_randomness(self) -> bool:
    """Whether the operator has random fields that only it reads."""

  @abc.abstractmethod
  def check_shared_randomness(
      self, name: str, available: Collection[str]
  ) -> None:
    """Raises if the operator, keyed by `name`, reads unknown shared fields."""

  @property
  @abc.abstractmethod
  def reads_water_budget(self) -> bool:
    """Whether the operator reads the model's precipitation plus evaporation."""

  @abc.abstractmethod
  def build(
      self,
      name: str,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
  ) -> Operator:
    """Builds the operator, keyed by `name` in the model."""


OPERATORS: registry.Registry[OperatorConfig] = registry.Registry('Operator')


def _column_network(
    *,
    component: str,
    network: networks.NetworkSelector,
    feature_names: Sequence[str],
    randomness: Mapping[str, features_lib.RandomFieldConfig],
    shared_randomness: Sequence[str],
    input_clip: float,
    features: dict[str, features_lib.Feature],
    parts: features_lib.FeatureParts,
    target_split_axes: dict[str, cx.Coordinate],
) -> features_lib.ColumnNetwork:
  """Column network from normalized prognostics and features to unit outputs."""
  component_features = features_lib.component_features(
      component=component,
      features=features,
      names=feature_names,
      randomness=randomness,
      shared_randomness=shared_randomness,
      parts=parts,
      own_key=_PROGNOSTICS,
      own_inputs=parts.prognostics,
      reads_state=True,
  )
  return features_lib.column_network(
      features=component_features,
      input_shapes=parts.state_shapes,
      target_split_axes=target_split_axes,
      network_factory=network.column_network_factory(),
      mesh=parts.mesh,
      rngs=parts.rngs,
      independent_axes=(parts.grids.levels,),
      input_clip=input_clip,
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

  @property
  def reads_water_budget(self) -> bool:
    return False

  @property
  def has_own_randomness(self) -> bool:
    return bool(self.randomness)

  def check_shared_randomness(self, name, available):
    features_lib.check_shared_randomness(
        f'Operator {name!r}', self.shared_randomness, available
    )

  def _levels(self) -> coordinates.PressureLevels:
    if self.pressure_levels is None:
      return coordinates.PressureLevels.with_era5_levels()
    return coordinates.PressureLevels(self.pressure_levels)

  def build(self, name, features, parts):
    levels = self._levels()
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        feature_names=self.features,
        randomness=self.randomness,
        shared_randomness=self.shared_randomness,
        input_clip=self.input_clip,
        features=features,
        parts=parts,
        target_split_axes={k: levels for k in self.variables},
    )
    return PressureLevelsOperator(
        correction=network,
        correction_scaling=model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.correction_scales),
            self.variables,
            levels,
        ),
        ylm_map=parts.grids.model,
        orography=parts.orography.model,
        levels=levels,
        sim_units=parts.sim_units,
        mesh=parts.mesh,
    )


@dataclasses.dataclass
class WaterBudgetConstraintConfig:
  """Constraint of predicted precipitation or evaporation by the water budget.

  The constrained variable is limited to its sign (precipitation positive,
  evaporation negative) and to the model's precipitation plus evaporation,
  and the other is diagnosed as the remainder. Requires the model's
  `water_budget` to be configured.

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

  @property
  def variable(self) -> str:
    """Name of the constrained variable."""
    return self.constrain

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
  water_budget_constraint: WaterBudgetConstraintConfig | None = None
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
    constraint = self.water_budget_constraint
    if constraint is not None and constraint.variable not in self.variables:
      raise ValueError(
          f'Water budget constrains {constraint.variable!r}, which'
          f' is not a predicted variable of {self.variables}.'
      )

  @property
  def reads_water_budget(self) -> bool:
    return self.water_budget_constraint is not None

  @property
  def has_own_randomness(self) -> bool:
    return bool(self.randomness)

  def check_shared_randomness(self, name, available):
    features_lib.check_shared_randomness(
        f'Operator {name!r}', self.shared_randomness, available
    )

  def build(self, name, features, parts):
    network = _column_network(
        component=f'Operator {name!r}',
        network=self.network,
        feature_names=self.features,
        randomness=self.randomness,
        shared_randomness=self.shared_randomness,
        input_clip=self.input_clip,
        features=features,
        parts=parts,
        target_split_axes={k: cx.Scalar() for k in self.variables},
    )
    return SurfaceOperator(
        network=network,
        standardization=model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.stds),
            self.variables,
            parts.grids.levels,
            shifts=parts.data.scale_table(self.means),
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
      parts: features_lib.FeatureParts,
  ) -> Operator:
    return self._operator.build(name, features, parts)
