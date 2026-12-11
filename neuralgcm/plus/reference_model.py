"""The model of a `ModelConfig` as NeuralGCM's reference hybrid model.

`build` returns a `neuralgcm.hybrid.atmosphere.LearnedParameterizationSpectralDycore`
whose learned and diagnostic components are those `ModelConfig` builds for a
plus `Model`, so the two models of one configuration can be trained and
compared side by side. Grids, orography, timesteps and the dynamical core's
filters also come from the configuration.

A plus `Model` shares values between components through `shared_values`. The
reference model instead shares the modules that compute them, as
`ModuleReaders` builds: components reading a shared random process hold one
`RandomnessFeatures` module, a water budget constraint holds the precipitation
plus evaporation diagnostic, and an operator observing a tendency diagnostic
holds that diagnostic. These modules are updated by the reference model, which
advances every random process it holds each physics step and updates its
tendency diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import final

from flax import nnx
from neuralgcm.base import defaults
from neuralgcm.base import operator_utils
from neuralgcm.hybrid import atmosphere
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import feature_transforms
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import transforms

_REMAT_FIELDS = {
    'none': None,
    'physics_step': 'remat_substep',
    'aggregation': 'remat_to_aggregate',
    'timestep': 'remat_advance',
}


@final
class ModuleReaders(features_lib.ValueReaders):
  """Reads of values by sharing the modules that compute them.

  Each shared random process is one module, held by every component reading
  it. The precipitation plus evaporation rate is read from the configured
  `precipitation_plus_evaporation` tendency diagnostic, which is built when a
  water budget constraint first reads it.
  """

  def __init__(self, config: model_lib.ModelConfig):
    self._config = config
    self._randomness: dict[str, transforms.TransformABC] = {}
    self._diagnostics: dict[str, nnx.Module] = {}

  def shared_randomness(self, name, parts):
    if name not in self._config.shared_randomness:
      raise ValueError(
          f'No shared random process {name!r}, available:'
          f' {sorted(self._config.shared_randomness)}.'
      )
    if name not in self._randomness:
      config = self._config.shared_randomness[name]
      self._randomness[name] = config.build_feature(name, parts).transform
    return self._randomness[name]

  def _p_plus_e_name(self) -> str:
    names = [
        name
        for name, selector in self._config.tendency_diagnostics.items()
        if selector.type == 'precipitation_plus_evaporation'
    ]
    if len(names) != 1:
      raise ValueError(
          'A water budget constraint needs one precipitation_plus_evaporation'
          f' tendency diagnostic, got {names}.'
      )
    return names[0]

  def water_budget(
      self, parts, *, var_to_constrain, precipitation_key, evaporation_key
  ):
    name = self._p_plus_e_name()
    if name not in self._diagnostics:
      selector = self._config.tendency_diagnostics[name]
      # The diagnostic reads no operators, which are not yet built.
      self._diagnostics[name] = selector.build(parts, {})
    return atm_transforms.ConstrainWaterBudget(
        p_plus_e_diagnostic=self._diagnostics[name],
        var_to_constrain=var_to_constrain,
        precipitation_key=precipitation_key,
        evaporation_key=evaporation_key,
        p_plus_e_key=tendency_diagnostics_lib.P_PLUS_E_KEY,
    )

  def diagnostic_operator(self, diagnostic, parts):
    del parts  # unused
    return observation_operators.TransformObservationOperator(
        feature_transforms.DiagnosticValueFeatures(diagnostic)
    )

  def tendency_diagnostic(
      self, name: str, build: Callable[[], nnx.Module]
  ) -> nnx.Module:
    if name not in self._diagnostics:
      self._diagnostics[name] = build()
    return self._diagnostics[name]


def build(
    config: model_lib.ModelConfig,
    mesh: parallelism.Mesh,
    data: model_data_lib.ModelData,
    rngs: nnx.Rngs,
) -> atmosphere.LearnedParameterizationSpectralDycore:
  """Builds the model of `config` as the reference hybrid model.

  Args:
    config: Configuration of the model.
    mesh: Mesh for the model grids.
    data: Values derived from data, on the model's grids.
    rngs: Random number generators for parameter initialization.

  Returns:
    The model, whose random processes advance every physics step.
  """
  parts = config._build_parts(  # pylint: disable=protected-access
      mesh, data, rngs, readers=ModuleReaders(config)
  )
  components = config._build_components_from_feature_parts(  # pylint: disable=protected-access
      parts.feature_parts, shared_randomness={}
  )
  grids = parts.grids
  timesteps = parts.timesteps
  dycore = parts.dycore
  corrections = components.assimilation_corrections
  assimilation_sources = {}
  for name, source in config.assimilation_sources.items():
    correction = corrections.get(name)
    assimilation_sources[name] = atmosphere.AssimilationSource(
        levels=source.levels(),
        correction=None if correction is None else correction.module,
        correction_timedelta=(
            None if correction is None else correction.timedelta
        ),
        data_key=source.data_key,
    )
  remat = {
      field: field == _REMAT_FIELDS[config.remat]
      for field in _REMAT_FIELDS.values()
      if field is not None
  }
  operators = {
      config.prognostics_data_key: (
          operator_utils.primitive_equations_state_operator(grids.model)
      )
  } | components.operators
  return atmosphere.LearnedParameterizationSpectralDycore(
      model_ylm_map=grids.model,
      dycore_ylm_map=grids.dycore,
      model_levels=grids.levels,
      model_orography=parts.feature_parts.orography.model,
      dycore_orography=parts.feature_parts.orography.dycore,
      model_timestep=timesteps.timestep,
      aggregate_every=timesteps.aggregate_every,
      parameterization_timestep=timesteps.physics_timestep,
      dycore_substeps=timesteps.dycore_substeps,
      time_integrator_cls=dycore.integrator_factory,
      modal_filter=dycore.modal_filter,
      step_filter=dycore.step_filter,
      learned_physics=components.learned_physics,
      tendency_diagnostics=components.tendency_diagnostics,
      assimilation_sources=assimilation_sources,
      assimilation_source_preference_order=list(config.assimilation_sources),
      prognostics_data_key=config.prognostics_data_key,
      operators=operators,
      units_mapping=defaults.DEFAULT_UNITS_MAPPING,
      sim_units=parts.sim_units,
      tracer_names=parts.tracers,
      mesh=grids.model.mesh,
      **remat,
  )
