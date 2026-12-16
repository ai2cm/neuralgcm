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

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, final

import coordax as cx
from flax import nnx
import jax
from neuralgcm.base import defaults
from neuralgcm.base import operator_utils
from neuralgcm.hybrid import atmosphere
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import diagnostics
from terrax.core import feature_transforms
from terrax.core import observation_operators
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import random_processes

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
  it. The precipitation plus evaporation rate is read from the one
  precipitation plus evaporation tendency diagnostic, which is built when a
  water budget constraint first reads it.

  Args:
    shared_random_features: Builders of the features of each shared random
      process, by name, see `ModelConfig.shared_random_features`.
    precipitation_plus_evaporation: Builders of the precipitation plus
      evaporation tendency diagnostics, by name, see
      `ModelConfig.precipitation_plus_evaporation`.
  """

  def __init__(
      self,
      shared_random_features: Mapping[
          str,
          Callable[
              [features_lib.FeatureParts], feature_transforms.RandomnessFeatures
          ],
      ],
      precipitation_plus_evaporation: Mapping[
          str,
          Callable[[features_lib.FeatureParts], diagnostics.DiagnosticModule],
      ],
  ):
    self._shared_random_features = dict(shared_random_features)
    self._p_plus_e = dict(precipitation_plus_evaporation)
    self._randomness: dict[str, feature_transforms.RandomnessFeatures] = {}
    self._diagnostics: dict[str, diagnostics.DiagnosticModule] = {}

  def shared_randomness(self, name, parts):
    if name not in self._shared_random_features:
      raise ValueError(
          f'No shared random process {name!r}, available:'
          f' {sorted(self._shared_random_features)}.'
      )
    if name not in self._randomness:
      self._randomness[name] = self._shared_random_features[name](parts)
    return self._randomness[name]

  def shared_random_processes(
      self,
  ) -> list[random_processes.RandomProcessModule]:
    """The shared random processes, in the order of their builders.

    Raises:
      ValueError: If a process has not been read, and so not built.
    """
    if unread := [
        k for k in self._shared_random_features if k not in self._randomness
    ]:
      raise ValueError(f'Shared random processes {unread} were not read.')
    return [
        self._randomness[name].random_process
        for name in self._shared_random_features
    ]

  def _p_plus_e_name(self) -> str:
    if len(self._p_plus_e) != 1:
      raise ValueError(
          'A water budget constraint needs one precipitation_plus_evaporation'
          f' tendency diagnostic, got {sorted(self._p_plus_e)}.'
      )
    [name] = self._p_plus_e
    return name

  def water_budget(
      self, parts, *, var_to_constrain, precipitation_key, evaporation_key
  ):
    name = self._p_plus_e_name()
    if name not in self._diagnostics:
      # The diagnostic reads no operators, which are not yet built.
      self._diagnostics[name] = self._p_plus_e[name](parts)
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
      self, name: str, build: Callable[[], diagnostics.DiagnosticModule]
  ) -> diagnostics.DiagnosticModule:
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
  readers = ModuleReaders(
      config.shared_random_features(), config.precipitation_plus_evaporation()
  )
  pieces = config.build_pieces(mesh, data, rngs, readers)
  return assemble(pieces, readers.shared_random_processes())


def assemble(
    pieces: model_lib.ModelPieces,
    shared_random_processes: Sequence[random_processes.RandomProcessModule],
) -> atmosphere.LearnedParameterizationSpectralDycore:
  """Assembles the reference hybrid model from the pieces of a model.

  Args:
    pieces: Pieces of the model, built with `ModuleReaders`, see
      `ModelConfig.build_pieces`.
    shared_random_processes: The shared random processes of `pieces`, see
      `ModuleReaders.shared_random_processes`.

  Returns:
    The model, whose random processes advance every physics step.
  """
  parts = pieces.parts
  components = pieces.components
  grids = parts.grids
  timesteps = parts.timesteps
  dycore = parts.dycore
  assimilation_sources = {
      name: atmosphere.AssimilationSource(
          levels=source.levels,
          # Built corrections are transforms, which `AssimilationCorrection`
          # types as the nnx modules they also are.
          correction=(
              None if source.correction is None else source.correction.module  # pyrefly: ignore[bad-argument-type]
          ),
          correction_timedelta=(
              None if source.correction is None else source.correction.timedelta
          ),
          data_key=source.data_key,
      )
      for name, source in pieces.assimilation_sources.items()
  }
  remat = {
      field: field == _REMAT_FIELDS[pieces.remat]
      for field in _REMAT_FIELDS.values()
      if field is not None
  }
  operators = {
      pieces.prognostics_data_key: (
          operator_utils.primitive_equations_state_operator(grids.model)
      )
  } | components.operators
  return PlusKeyedSpectralDycore(
      shared_random_processes=shared_random_processes,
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
      assimilation_source_preference_order=list(assimilation_sources),
      prognostics_data_key=pieces.prognostics_data_key,
      operators=operators,
      units_mapping=defaults.DEFAULT_UNITS_MAPPING,
      sim_units=parts.sim_units,
      tracer_names=parts.tracers,
      mesh=grids.model.mesh,
      **remat,
  )


def _split(rng: cx.Field, n: int) -> tuple[cx.Field, ...]:
  return cx.cmap(lambda k: tuple(jax.random.split(k, n)))(rng)


def _sample(
    # Transforms and operators are Protocols, built as nnx modules.
    modules: Iterable[Any],
    rng: cx.Field,
    exclude: Sequence[random_processes.RandomProcessModule],
) -> None:
  """Samples the processes of `modules` from `rng` as `NnxAdapter` does.

  `rng` is split across the processes in traversal order, skipping those in
  `exclude`.
  """
  processes = [
      process
      for module in modules
      if module is not None
      for process in module_utils.retrieve_subclass_modules(
          module, random_processes.RandomProcessModule
      )
      if not any(process is e for e in exclude)
  ]
  for process, key in zip(processes, _split(rng, len(processes))):
    process.unconditional_sample(key)


@final
class PlusKeyedSpectralDycore(atmosphere.LearnedParameterizationSpectralDycore):
  """The reference model, sampling random processes from keys as plus does.

  Terrax's `initialize_random_processes` splits one key across every random
  process of the model. A plus `Model.initial_state` splits it into keys of
  the physics step, the operators, the initializer and the shared random
  processes, in that order, and splits those of the operators and shared
  processes again across them. This model samples its processes from the
  same keys, so that both backends of a configuration draw the same samples.
  """

  def __init__(
      self,
      *,
      shared_random_processes: Sequence[random_processes.RandomProcessModule],
      **kwargs: Any,
  ):
    """Initializes the model.

    Args:
      shared_random_processes: Random processes of the plus model's shared
        randomness, in its order. They are held by the components reading
        them.
      **kwargs: Arguments of `LearnedParameterizationSpectralDycore`.
    """
    super().__init__(**kwargs)
    self.shared_random_processes = nnx.data(list(shared_random_processes))

  @module_utils.ensure_unchanged_state_structure
  def initialize_random_processes(self, rng: cx.Field) -> None:
    shared = self.shared_random_processes
    physics_rng, operators_rng, initializer_rng, shared_rng = _split(rng, 4)
    _sample([self.learned_physics], physics_rng, shared)
    for operator, key in zip(
        self.operators.values(), _split(operators_rng, len(self.operators))
    ):
      _sample([operator], key, shared)
    # Plus samples the correction of the initializing source only. Each is
    # sampled from the key, so whichever initializes the model matches.
    for source in self.assimilation_sources.values():
      _sample([source.correction], initializer_rng, shared)
    for process, key in zip(
        self.shared_random_processes,
        _split(shared_rng, len(self.shared_random_processes)),
    ):
      _sample([process], key, [])
