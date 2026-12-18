"""Equivalence tests of `Model` against the reference hybrid model."""

# Tests build models in steps, through private `ModelConfig` methods, to
# assemble toy components or copy reference state into built ones.
# pylint: disable=protected-access

import copy
import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
import dacite
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from neuralgcm.base import operator_utils
from neuralgcm.hybrid import atmosphere as hybrid_atmosphere
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import initializers
from neuralgcm.plus import learned_physics
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import networks
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import orography
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus import water_budget as water_budget_lib
from neuralgcm.plus.scripts import make_demo_model_data
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
import pytest
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import random_processes
from terrax.core import time_integrators
from terrax.core import transforms
from terrax.core import typing

_FORCING_KEY = 'ocean'
_SST = 'sea_surface_temperature'
_START = '2020-01-01T00:00'
_SOURCE = 'pressure'
_DATA_PRESSURE_LEVELS = (200, 300, 500, 700, 850, 1000)
_SOURCE_PRESSURE_LEVELS = [300.0, 500.0, 850.0, 1000.0]
# Toy components replace the configured learned physics.
_UNUSED_LEARNED_PHYSICS = learned_physics.LearnedPhysicsConfig(
    network=networks.NetworkSelector(
        'epd', {'hidden_size': 8, 'num_process_blocks': 1}
    ),
    tendency_scales='physics_tendency',
)
_PHYSICS_GRF = 'physics_grf'
_CORRECTION_GRF = 'correction_grf'
_SHARED_GRF = 'observe_grf'
_P_PLUS_E = water_budget_lib.P_PLUS_E_KEY
_INTERVAL = '1hr'
_INTERVAL_KEYS = tuple(
    f'{k}_{_INTERVAL}' for k in ('total_precipitation', 'total_evaporation')
)
_EVAPORATION = 'mean_evaporation_rate'

# Toy components come in pairs computing the same outputs: stateful modules
# of the reference model, which read their random processes and forcings
# themselves, and components of `Model`, given samples and forcing values.
# Each pair shares the function computing its outputs from those inputs.


def _grf_kwargs(ylm_map, dt, sim_units, n_fields):
  return dict(
      ylm_map=ylm_map,
      dt=dt,
      sim_units=sim_units,
      n_fields=n_fields,
      correlation_time_type=nnx.Param,
      correlation_length_type=nnx.Param,
  )


def _reference_grf(rngs, **kwargs):
  grf_cls = random_processes.VectorizedGaussianRandomField
  return grf_cls.with_range_of_scales(rngs=rngs, **kwargs)


def _random_field(coord, **kwargs):
  grf_cls = pending_random_processes.FunctionalVectorizedGaussianRandomField
  return features_lib.RandomField(grf_cls.with_range_of_scales(**kwargs), coord)


def _reference_sst(ylm_map):
  return dynamic_io.DynamicInputSlice(
      keys_to_coords={_SST: ylm_map.lon_lat_grid}, observation_key=_FORCING_KEY
  )


def _sst_read(ylm_map):
  return features_lib.ForcingRead(_FORCING_KEY, {_SST: ylm_map.lon_lat_grid})


def _physics_tendencies(scale, ylm_map, prognostics, noise, sst):
  """Tendencies from prognostics, modal noise and sea surface temperature."""
  noise = cx.field(jnp.asarray(noise.data).sum(axis=0), ylm_map.ylm_grid)
  tendencies = {k: scale * v for k, v in prognostics.items() if k != 'time'}
  tendencies['log_surface_pressure'] += 1e-7 * noise + 1e-12 * (
      ylm_map.to_modal(sst)
  )
  return tendencies


class _ReferencePhysics(nnx.Module):
  """Learned physics of the reference, see `_Physics`."""

  def __init__(self, ylm_map, dt, sim_units, rngs):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(-1e-6))
    self.grf = _reference_grf(rngs, **_grf_kwargs(ylm_map, dt, sim_units, 2))
    self.forcing = _reference_sst(ylm_map)

  def __call__(self, prognostics):
    return _physics_tendencies(
        self.scale.get_value(),
        self.ylm_map,
        prognostics,
        self.grf.state_values(self.ylm_map.ylm_grid),
        self.forcing(prognostics['time'])[_SST],
    )


class _Physics(nnx.Module):
  """State-dependent learned physics with a random field and a forcing."""

  def __init__(self, ylm_map, dt, sim_units):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(-1e-6))
    self.randomness = nnx.data({
        _PHYSICS_GRF: _random_field(
            ylm_map.ylm_grid, **_grf_kwargs(ylm_map, dt, sim_units, 2)
        )
    })
    self.forcing_reads = (_sst_read(ylm_map),)

  def __call__(self, inputs, forcing_values, samples):
    return _physics_tendencies(
        self.scale.get_value(),
        self.ylm_map,
        inputs,
        samples[_PHYSICS_GRF],
        forcing_values[_FORCING_KEY][_SST],
    )


def _correction_outputs(scale, ylm_map, levels, inputs, noise, sst):
  """Corrections of temperature and winds.

  They are built from the column-mean input temperature, modal noise and sea
  surface temperature.
  """
  grid = ylm_map.lon_lat_grid
  temperature = jnp.asarray(inputs['temperature'].data)
  column_mean = temperature.mean(axis=tuple(range(temperature.ndim - 2)))
  ylm_grid = ylm_map.ylm_grid
  noise = ylm_map.to_nodal(
      cx.field(jnp.asarray(noise.data).sum(axis=0), ylm_grid)
  )
  base = (
      scale * (column_mean - column_mean.mean())
      + 1e-3 * noise.data
      + 1e-6 * (jnp.asarray(sst.data) - 280.0)
  )
  volume = cx.coords.compose(levels, grid)
  profile = jnp.linspace(0.5, 1.0, levels.shape[0])[:, None, None]
  as_volume = lambda c: cx.field(c * profile * base[None], volume)
  return {
      'temperature': as_volume(1.0),
      'u_component_of_wind': as_volume(10.0),
      'v_component_of_wind': as_volume(-10.0),
  }


class _ReferenceCorrection(nnx.Module):
  """Assimilation correction of the reference, see `_Correction`."""

  def __init__(self, ylm_map, levels, dt, sim_units, rngs):
    self.ylm_map = ylm_map
    self.levels = levels
    self.scale = nnx.Param(jnp.array(1e-2))
    self.grf = _reference_grf(rngs, **_grf_kwargs(ylm_map, dt, sim_units, 1))
    self.forcing = _reference_sst(ylm_map)

  def __call__(self, inputs):
    return _correction_outputs(
        self.scale.get_value(),
        self.ylm_map,
        self.levels,
        inputs,
        self.grf.state_values(self.ylm_map.ylm_grid),
        self.forcing(inputs['time'])[_SST],
    )


class _Correction(nnx.Module):
  """Assimilation correction with a parameter, a random field and a forcing."""

  def __init__(self, ylm_map, levels, dt, sim_units):
    self.ylm_map = ylm_map
    self.levels = levels
    self.scale = nnx.Param(jnp.array(1e-2))
    self.randomness = nnx.data({
        _CORRECTION_GRF: _random_field(
            ylm_map.ylm_grid, **_grf_kwargs(ylm_map, dt, sim_units, 1)
        )
    })
    self.forcing_reads = (_sst_read(ylm_map),)

  def __call__(self, inputs, forcing_values, samples):
    return _correction_outputs(
        self.scale.get_value(),
        self.ylm_map,
        self.levels,
        inputs,
        samples[_CORRECTION_GRF],
        forcing_values[_FORCING_KEY][_SST],
    )


class _EditedCorrection(nnx.Module):
  """A correction with one output dropped or one extra output, if given."""

  def __init__(self, correction, drop, extra):
    self.correction = correction
    self.drop = drop
    self.extra = extra

  @property
  def forcing_reads(self):
    return self.correction.forcing_reads

  @property
  def randomness(self):
    return self.correction.randomness

  def __call__(self, inputs, forcing_values, samples):
    outputs = dict(self.correction(inputs, forcing_values, samples))
    if self.drop is not None:
      del outputs[self.drop]
    if self.extra is not None:
      outputs[self.extra] = outputs['temperature']
    return outputs


def _calibrated_norm(grid):
  """Normalization of surface pressure with calibrated statistics."""
  norm = transforms.StreamNorm({'lsp': cx.Scalar()})
  lat = np.deg2rad(np.asarray(grid.fields['latitude'].data))
  sample = 11.5 + 0.1 * np.cos(lat)[None, :] * np.ones(grid.shape)
  norm.stream_norm({'lsp': cx.field(sample, grid)}, update_stats=True)
  return norm


def _evaporation(scale, norm, ylm_map, inputs, noise, sst):
  """Evaporation from normalized surface pressure, noise and SST."""
  grid = ylm_map.lon_lat_grid
  noise = jnp.asarray(noise.data).sum(axis=0)
  lsp = ylm_map.to_nodal(inputs['log_surface_pressure'])
  normalized = jnp.asarray(norm({'lsp': lsp})['lsp'].data)
  warming = 1e-2 * (jnp.asarray(sst.data) - 280.0)
  evaporation = -scale * (1.0 + normalized + noise + warming)
  return {_EVAPORATION: cx.field(evaporation, grid)}


class _ReferenceSurface(transforms.TransformABC):
  """Surface transform of the reference, see `_SurfaceNetwork`."""

  def __init__(self, ylm_map, randomness, constraint):
    self.ylm_map = ylm_map
    self.randomness = randomness
    self.constraint = constraint
    self.scale = nnx.Param(jnp.array(3e-5))
    self.norm = _calibrated_norm(ylm_map.lon_lat_grid)
    self.forcing = _reference_sst(ylm_map)

  def __call__(self, inputs):
    noise = self.randomness(inputs)[_SHARED_GRF]
    return self.constraint(
        _evaporation(
            self.scale.get_value(),
            self.norm,
            self.ylm_map,
            inputs,
            noise,
            self.forcing(inputs['time'])[_SST],
        )
    )


class _SurfaceNetwork(nnx.Module):
  """Predicts evaporation from surface pressure, a shared field and SST."""

  def __init__(self, ylm_map):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(3e-5))
    self.norm = _calibrated_norm(ylm_map.lon_lat_grid)
    self.randomness = nnx.data({})
    self.forcing_reads = (_sst_read(ylm_map),)

  def __call__(self, inputs, forcing_values, samples):
    return _evaporation(
        self.scale.get_value(),
        self.norm,
        self.ylm_map,
        inputs,
        samples[_SHARED_GRF],
        forcing_values[_FORCING_KEY][_SST],
    )


@dataclasses.dataclass
class _ReferenceComponents:
  """Components of the reference model."""

  learned_physics: nnx.Module
  correction: nnx.Module | None = None
  tendency_diagnostics: dict[str, nnx.Module] = dataclasses.field(
      default_factory=dict
  )
  operators: dict[str, typing.ObservationOperator] = dataclasses.field(
      default_factory=dict
  )


def _reference_components(grids, model_timesteps, sim_units, with_correction):
  dt = model_timesteps.physics_timestep
  correction = None
  if with_correction:
    correction = _ReferenceCorrection(
        grids.model, grids.levels, dt, sim_units, nnx.Rngs(1)
    )
  return _ReferenceComponents(
      learned_physics=_ReferencePhysics(
          grids.model, dt, sim_units, nnx.Rngs(0)
      ),
      correction=correction,
  )


def _reference_coupled_components(grids, model_timesteps, sim_units):
  """Reference components coupled like the demo's surface and precipitation.

  A surface operator reads a random process and a precipitation plus
  evaporation diagnostic, and is also called by an interval diagnostic,
  whose values a precipitation operator reads.
  """
  grid = grids.model.lon_lat_grid
  dt = model_timesteps.physics_timestep
  grf = _reference_grf(
      nnx.Rngs(2), **_grf_kwargs(grids.model, dt, sim_units, 2)
  )
  extract_p_plus_e = atm_diagnostics.ExtractPrecipitationPlusEvaporation(
      ylm_map=grids.model,
      levels=grids.levels,
      moisture_species=test_utils.TRACER_NAMES,
      sim_units=sim_units,
  )
  p_plus_e = diagnostics.InstantDiagnostic(extract_p_plus_e, {_P_PLUS_E: grid})
  surface = observation_operators.TransformObservationOperator(
      _ReferenceSurface(
          grids.model,
          feature_transforms.RandomnessFeatures(
              random_process=grf, coord=grid, feature_name=_SHARED_GRF
          ),
          atm_transforms.ConstrainWaterBudget(
              p_plus_e_diagnostic=p_plus_e,
              var_to_constrain=_EVAPORATION,
              precipitation_key='precipitation',
              evaporation_key=_EVAPORATION,
          ),
      )
  )
  precip_and_evap = diagnostics.IntervalDiagnostic(
      atm_diagnostics.ExtractPrecipitationAndEvaporation(
          observation_operator=surface,
          operator_query={_EVAPORATION: grid},
          extract_p_plus_e=extract_p_plus_e,
          dt=dt,
          evaporation_key=_EVAPORATION,
          output_precipitation_key='total_precipitation',
          output_evaporation_key='total_evaporation',
          evaporation_scaling='cumulative',
          precipitation_scaling='cumulative',
          sim_units=sim_units,
      ),
      {k: grid for k in ('total_precipitation', 'total_evaporation')},
      interval={_INTERVAL: np.timedelta64(1, 'h')},
      resolution=np.timedelta64(30, 'm'),
  )
  return _ReferenceComponents(
      learned_physics=_ReferencePhysics(
          grids.model, dt, sim_units, nnx.Rngs(0)
      ),
      tendency_diagnostics={
          'p_plus_e': p_plus_e,
          'precip_and_evap': precip_and_evap,
      },
      operators={
          'surface': surface,
          'precip': observation_operators.TransformObservationOperator(
              feature_transforms.DiagnosticValueFeatures(precip_and_evap)
          ),
      },
  )


def _components(
    parts,
    with_correction=False,
    correction_timedelta=None,
    edit_correction=None,
):
  """Toy components of `Model` equal to those of `_reference_components`."""
  grids = parts.grids
  dt = parts.timesteps.physics_timestep
  corrections: dict[str, initializers.AssimilationCorrection] = {}
  if with_correction:
    correction = _Correction(grids.model, grids.levels, dt, parts.sim_units)
    if edit_correction is not None:
      correction = edit_correction(correction)
    corrections[_SOURCE] = initializers.AssimilationCorrection(
        correction, _timedelta_coord(correction_timedelta)
    )
  return model_lib._ModelComponents(
      learned_physics=_Physics(grids.model, dt, parts.sim_units),
      water_budget=None,
      operators={},
      assimilation_corrections=corrections,
      shared_randomness={},
  )


def _coupled_components(parts, with_water_budget=True):
  """Toy components equal to those of `_reference_coupled_components`.

  Args:
    parts: Parts of the model.
    with_water_budget: Whether the model diagnoses the water budget, which
      the surface operator's constraint reads, and accumulates precipitation
      and evaporation, which the precipitation operator observes.

  Returns:
    The components.
  """
  grids = parts.grids
  dt = parts.timesteps.physics_timestep
  grid = grids.model.lon_lat_grid
  operators: dict[str, operators_lib.Operator] = {
      'surface': operators_lib.SurfaceOperator(
          network=_SurfaceNetwork(grids.model),
          standardization=transforms.Identity(),
          water_budget_constraint=operators_lib.WaterBudgetConstraintConfig(
              _EVAPORATION
          ).build(),
      )
  }
  water_budget = None
  if with_water_budget:
    water_budget = water_budget_lib.WaterBudgetConfig(
        water_budget_lib.AccumulationConfig(
            operator='surface',
            intervals={_INTERVAL: '1h'},
            resolution='30 minutes',
        )
    ).build(parts.feature_parts, operators)
    assert water_budget.accumulation is not None
    operators['precip'] = operators_lib.DiagnosticsOperator(
        water_budget.accumulation.value_names
    )
  return model_lib._ModelComponents(
      learned_physics=_Physics(grids.model, dt, parts.sim_units),
      water_budget=water_budget,
      operators=operators,
      assimilation_corrections={},
      shared_randomness={
          _SHARED_GRF: _random_field(
              grid, **_grf_kwargs(grids.model, dt, parts.sim_units, 2)
          )
      },
  )


def _config(separate_dycore, remat: model_lib.Remat = 'none', source=None):
  return model_lib.ModelConfig(
      timesteps=timesteps.TimestepsConfig(
          timestep='2h',
          aggregate_every='1h',
          physics_timestep='30 minutes',
          dycore_substeps=2,
      ),
      grids=test_utils.small_grids_config(separate_dycore),
      dycore=dycore_lib.DycoreConfig(filters=[]),
      learned_physics=_UNUSED_LEARNED_PHYSICS,
      assimilation_sources={} if source is None else {_SOURCE: source.config},
      remat=remat,
  )


def _assemble(config, components, separate_dycore=False):
  """Builds a model of `config` with components built by `components`."""
  parts = config._build_parts(
      parallelism.Mesh(),
      test_utils.model_data(
          test_utils.small_grids(separate_dycore).model.lon_lat_grid
      ),
      nnx.Rngs(0),
  )
  return config._assemble(parts, components(parts))


def _build(
    separate_dycore,
    remat: model_lib.Remat = 'none',
    source=None,
    with_correction=None,
    edit_correction=None,
):
  if with_correction is None:
    with_correction = source is not None
  return _assemble(
      _config(separate_dycore, remat, source),
      functools.partial(
          _components,
          with_correction=with_correction,
          correction_timedelta=(
              None if source is None else source.correction_timedelta
          ),
          edit_correction=edit_correction,
      ),
      separate_dycore,
  )


def _reference_model(
    model, remat: model_lib.Remat = 'none', source=None, components=None
):
  """The reference model with the same components and settings as `model`.

  Args:
    model: Model whose settings to use.
    remat: Remat setting of `model`, mapped to the reference's remat flags.
    source: Assimilation source of `model`, if any.
    components: Components of the reference, by default those of
      `_reference_components`.

  Returns:
    The reference model.
  """
  dycore = model.physics_step.dycore
  model_timesteps = model.timesteps
  grids = test_utils.small_grids(dycore.to_dycore is not None)
  separate = grids.has_separate_dycore_grid
  orographies = orography.OrographyConfig().build(
      grids,
      test_utils.model_data(grids.model.lon_lat_grid),
      test_utils.SIM_UNITS,
      nnx.Rngs(0),
  )
  if components is None:
    components = _reference_components(
        grids,
        model_timesteps,
        test_utils.SIM_UNITS,
        with_correction=source is not None,
    )
  sources = {}
  if source is not None:
    sources[_SOURCE] = hybrid_atmosphere.AssimilationSource(
        levels=coordinates.PressureLevels(source.pressure_levels),
        # Typed as a Transform, but takes any module mapping inputs to outputs.
        correction=components.correction,  # pyrefly: ignore[bad-argument-type]
        correction_timedelta=_correction_timedelta(source),
        data_key=source.data_key,
    )
  return hybrid_atmosphere.LearnedParameterizationSpectralDycore(
      model_ylm_map=grids.model,
      model_levels=grids.levels,
      model_orography=orographies.model,
      model_timestep=model_timesteps.timestep,
      modal_filter=dycore.modal_filter,
      # Typed as a Transform, but takes any module mapping inputs to outputs.
      learned_physics=components.learned_physics,  # pyrefly: ignore[bad-argument-type]
      dycore_ylm_map=grids.dycore if separate else None,
      dycore_orography=orographies.dycore if separate else None,
      tracer_names=test_utils.TRACER_NAMES,
      parameterization_timestep=model_timesteps.physics_timestep,
      aggregate_every=model_timesteps.aggregate_every,
      dycore_substeps=model_timesteps.dycore_substeps,
      time_integrator_cls=time_integrators.ImexRk3Sil,
      step_filter=dycore.step_filter,
      tendency_diagnostics=components.tendency_diagnostics,
      # dict is invariant, and terrax types this with its operator Protocol.
      operators=components.operators,  # pyrefly: ignore[bad-argument-type]
      remat_substep=(remat == 'physics_step'),
      remat_to_aggregate=(remat == 'aggregation'),
      remat_advance=(remat == 'timestep'),
      mesh=grids.model.mesh,
      sim_units=test_utils.SIM_UNITS,
      assimilation_sources=sources,
  )


def _timedelta_coord(timedelta):
  if timedelta is None:
    return None
  deltas = [timesteps.parse_timedelta(t) for t in timedelta]
  return coordinates.TimeDelta(np.array(deltas))


def _correction_timedelta(source):
  return _timedelta_coord(source.correction_timedelta)


def _source_inputs(grids, source):
  time = cx.field(jdt.to_datetime(_START))  # pyrefly: ignore[bad-argument-type]
  dataset = test_utils.pressure_level_dataset(
      grids.model.lon_lat_grid,
      coordinates.PressureLevels(_DATA_PRESSURE_LEVELS),
      time,
      _correction_timedelta(source),
  )
  return {source.data_key: dataset}


def _forcings(grids):
  grid = grids.model.lon_lat_grid
  timedelta = coordinates.TimeDelta(np.arange(8, dtype='timedelta64[h]'))
  time = jdt.to_datetime(_START) + jdt.to_timedelta(1, 'h') * np.arange(8)
  sst = 280.0 + np.arange(8)[:, None, None] * np.cos(
      np.deg2rad(grid.fields['latitude'].data)
  )[None, None, :] * np.ones(grid.shape)
  return {
      _FORCING_KEY: {
          _SST: cx.field(sst, cx.coords.compose(timedelta, grid)),
          'time': cx.field(time, timedelta),  # pyrefly: ignore[bad-argument-type]
      }
  }


def _inputs(grids):
  time = cx.field(jdt.to_datetime(_START))  # pyrefly: ignore[bad-argument-type]
  state = test_utils.initial_state(grids) | {'time': time}
  return {'nondim_atmosphere_prognostics': state}


def _initial_state(model, grids):
  return model.initial_state(
      _inputs(grids), _forcings(grids), cx.field(jax.random.key(0))
  )


def _init_reference_physics(reference, rng):
  """Samples the reference's learned physics as `Model.initial_state` does."""
  demo_test_utils.sample_random_processes(
      reference.learned_physics, demo_test_utils.model_rngs(rng).physics
  )


def _unwrap_keys(x):
  if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
    return jax.random.key_data(x)
  return x


def _assert_trees_equal(actual, expected):
  jax.tree.map(
      lambda a, b: np.testing.assert_array_equal(
          _unwrap_keys(a), _unwrap_keys(b)
      ),
      actual,
      expected,
  )


def _assert_fields_equal(test, actual, expected):
  test.assertEqual(set(actual), set(expected))
  for k in expected:
    test.assertEqual(actual[k].coordinate, expected[k].coordinate, msg=k)
    np.testing.assert_array_equal(actual[k].data, expected[k].data, err_msg=k)


def _model_values(model):
  """Copies of the values of every variable of `model`."""
  return jax.tree.map(
      lambda x: np.asarray(_unwrap_keys(x)), nnx.as_pure(nnx.state(model))
  )


class ModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='shared_grid', separate_dycore=False, remat='none'),
      dict(
          testcase_name='separate_dycore_grid',
          separate_dycore=True,
          remat='none',
      ),
      dict(
          testcase_name='remat_physics_step',
          separate_dycore=False,
          remat='physics_step',
      ),
      dict(
          testcase_name='remat_aggregation',
          separate_dycore=False,
          remat='aggregation',
      ),
      dict(
          testcase_name='remat_timestep',
          separate_dycore=False,
          remat='timestep',
      ),
  )
  def test_matches_reference_model(self, separate_dycore, remat):
    model = _build(separate_dycore, remat)
    reference = _reference_model(model, remat)
    grids = test_utils.small_grids(separate_dycore)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    _init_reference_physics(reference, rng)
    reference.update_dynamic_inputs(forcings)
    _assert_fields_equal(
        self, state.prognostics, reference.prognostics.get_value()
    )

    queries: typing.Queries = {
        'atmosphere_prognostics': {
            'temperature': cx.coords.compose(
                grids.levels, grids.model.lon_lat_grid
            ),
            'surface_pressure': grids.model.lon_lat_grid,
        },
        'nondim_atmosphere_prognostics': {
            'divergence': cx.coords.compose(
                grids.levels, grids.model.lon_lat_grid
            ),
        },
    }
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        expected = reference.prognostics.get_value()
        _assert_fields_equal(self, state.prognostics, expected)
        self.assertEqual(
            state.prognostics['time'],
            inputs['nondim_atmosphere_prognostics']['time']
            + (step + 1) * model.timestep,
        )
        actual_obs = model.observe(state, queries, forcings)
        expected_obs = reference.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual_obs[k], expected_obs[k])

  @pytest.mark.slow
  def test_gradient_matches_reference_model(self):
    model = _build(separate_dycore=False)
    reference = _reference_model(model)
    grids = test_utils.small_grids(False)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(0))
    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    _init_reference_physics(reference, rng)
    reference.update_dynamic_inputs(forcings)

    def loss(model, state):
      state = model.step(state, forcings)
      return jnp.mean(state.prognostics['temperature'].data ** 2)

    def reference_loss(reference):
      reference.advance()
      temperature = reference.prognostics.get_value()['temperature']
      return jnp.mean(temperature.data**2)

    grads = nnx.grad(loss)(model, state)
    reference_grads = nnx.grad(reference_loss)(reference)
    scale_grad = grads['physics_step']['learned_physics']['scale']
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)
    np.testing.assert_array_equal(
        scale_grad.get_value(),
        reference_grads['learned_physics']['scale'].get_value(),
    )

  def test_jitted_step_matches_eager(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    eager = model.step(state, forcings)
    jitted = nnx.jit(lambda m, s: m.step(s, forcings))(model, state)
    # Compilation reorders floating point operations, so results agree only to
    # round-off. The largest measured difference relative to a field's maximum
    # magnitude is 1.8e-7 (divergence), so tolerances are 1e-6 of it.
    for k, expected in eager.prognostics.items():
      if k == 'time':
        self.assertEqual(jitted.prognostics[k], expected)
        continue
      np.testing.assert_allclose(
          np.asarray(jitted.prognostics[k].data),
          np.asarray(expected.data),
          rtol=0,
          atol=1e-6 * np.abs(np.asarray(expected.data)).max(),
          err_msg=k,
      )

  def test_step_is_pure(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    first = model.step(state, forcings)
    second = model.step(state, forcings)
    _assert_trees_equal(first, second)

  def test_missing_forcings_raises(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    with self.assertRaisesRegex(ValueError, _FORCING_KEY):
      model.step(state, {})

  def test_forcings_spec_lists_forcings_read(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    data_specs.validate_inputs(_forcings(grids), model.forcings_spec)
    self.assertEqual(set(model.forcings_spec), {_FORCING_KEY})
    self.assertEqual(set(model.forcings_spec[_FORCING_KEY]), {_SST, 'time'})

  def test_ambiguous_initial_inputs_raise(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    inputs = _inputs(grids)
    inputs['atmosphere_prognostics'] = inputs['nondim_atmosphere_prognostics']
    with self.assertRaisesRegex(ValueError, 'exactly one'):
      model.initial_state(inputs, _forcings(grids), cx.field(jax.random.key(0)))

  def test_invalid_remat_raises_at_config(self):
    with self.assertRaisesRegex(ValueError, 'remat'):
      # An invalid value on purpose, so it is not of the Remat type.
      _config(separate_dycore=False, remat='bogus')  # pyrefly: ignore[bad-argument-type]

  @parameterized.named_parameters(
      dict(testcase_name='diagnostics', key='diagnostics'),
      dict(testcase_name='nondim_prefix', key='nondim_x'),
      dict(testcase_name='prognostics', key='atmosphere_prognostics'),
  )
  def test_reserved_operator_key_raises(self, key):
    def components(parts):
      built = _components(parts)
      built.operators = {
          key: operators_lib.PrognosticsOperator(
              operator_utils.primitive_equations_state_operator(
                  parts.grids.model
              )
          )
      }
      return built

    with self.assertRaisesRegex(ValueError, repr(key)):
      _assemble(_config(separate_dycore=False), components)


@dataclasses.dataclass(frozen=True)
class _Source:
  """An assimilation source and the input timedeltas of its toy correction."""

  config: initializers.AssimilationSourceConfig
  correction_timedelta: list[str] | None = None

  @property
  def data_key(self):
    return self.config.data_key

  @property
  def pressure_levels(self):
    return self.config.pressure_levels


def _source(correction_timedelta=None):
  return _Source(
      initializers.AssimilationSourceConfig(
          pressure_levels=_SOURCE_PRESSURE_LEVELS
      ),
      correction_timedelta,
  )


class AssimilationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='current_inputs',
          correction_timedelta=None,
          separate_dycore=False,
      ),
      dict(
          testcase_name='correction_timedelta',
          correction_timedelta=['-6h', '0h'],
          separate_dycore=False,
      ),
      dict(
          testcase_name='separate_dycore_grid',
          correction_timedelta=None,
          separate_dycore=True,
      ),
  )
  def test_matches_reference_model(self, correction_timedelta, separate_dycore):
    source = _source(correction_timedelta)
    model = _build(separate_dycore, source=source)
    reference = _reference_model(model, source=source)
    grids = test_utils.small_grids(separate_dycore)
    inputs = _source_inputs(grids, source)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    _init_reference_physics(reference, rng)
    demo_test_utils.sample_random_processes(
        reference.assimilation_sources[_SOURCE].correction,
        demo_test_utils.model_rngs(rng).initializer,
    )
    reference.update_dynamic_inputs(forcings)
    reference.assimilate(inputs)
    _assert_fields_equal(
        self, state.prognostics, reference.prognostics.get_value()
    )

    state = model.step(state, forcings)
    reference.advance()
    _assert_fields_equal(
        self, state.prognostics, reference.prognostics.get_value()
    )

  def test_correction_changes_state(self):
    source = _source()
    grids = test_utils.small_grids(False)
    inputs = _source_inputs(grids, source)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(0))
    corrected = _build(False, source=source).initial_state(
        inputs, forcings, rng
    )
    uncorrected = _build(
        False, source=source, with_correction=False
    ).initial_state(inputs, forcings, rng)
    for k in ('temperature', 'divergence', 'vorticity'):
      with self.subTest(k):
        corrected_data = np.asarray(corrected.prognostics[k].data)
        self.assertTrue(np.isfinite(corrected_data).all())
        self.assertFalse(
            np.array_equal(
                corrected_data, np.asarray(uncorrected.prognostics[k].data)
            )
        )

  def test_prognostics_take_precedence(self):
    source = _source()
    model = _build(False, source=source)
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(0))
    both = _inputs(grids) | _source_inputs(grids, source)
    expected = model.initial_state(_inputs(grids), forcings, rng)
    actual = model.initial_state(both, forcings, rng)
    _assert_fields_equal(self, actual.prognostics, expected.prognostics)

  def test_gradient_reaches_correction(self):
    source = _source()
    model = _build(False, source=source)
    grids = test_utils.small_grids(False)
    inputs = _source_inputs(grids, source)
    forcings = _forcings(grids)

    def loss(model):
      state = model.initial_state(inputs, forcings, cx.field(jax.random.key(0)))
      return (state.prognostics['temperature'].data ** 2).mean()

    grads = nnx.grad(loss)(model)
    source_grads = grads['initializer']['initializers'][1]
    grad = source_grads['correction']['scale']
    self.assertNotEqual(float(grad.get_value()), 0.0)

  def test_missing_dataset_raises(self):
    model = _build(False, source=_source())
    grids = test_utils.small_grids(False)
    with self.assertRaisesRegex(ValueError, 'No initialization dataset'):
      model.initial_state(
          {'other': {}}, _forcings(grids), cx.field(jax.random.key(0))
      )

  def test_missing_variable_raises(self):
    source = _source()
    model = _build(False, source=source)
    grids = test_utils.small_grids(False)
    inputs = _source_inputs(grids, source)
    del inputs[source.data_key]['geopotential']
    with self.assertRaisesRegex(ValueError, 'geopotential'):
      model.initial_state(inputs, _forcings(grids), cx.field(jax.random.key(0)))

  def test_inputs_spec_accepts_inputs(self):
    grids = test_utils.small_grids(False)
    for timedelta in (None, ['-6h', '0h']):
      with self.subTest(str(timedelta)):
        source = _source(timedelta)
        model = _build(False, source=source)
        spec = model.inputs_spec
        data_specs.validate_inputs(_inputs(grids), spec)
        data_specs.validate_inputs(_source_inputs(grids, source), spec)

  def test_inputs_spec_rejects_source_without_correction_timedelta(self):
    grids = test_utils.small_grids(False)
    model = _build(False, source=_source(['-6h', '0h']))
    with self.assertRaisesRegex(ValueError, 'TimeDelta'):
      data_specs.validate_inputs(
          _source_inputs(grids, _source()), model.inputs_spec
      )

  def test_correction_without_source_raises(self):
    with self.assertRaisesRegex(ValueError, 'no assimilation source'):
      _build(False, with_correction=True)

  @parameterized.named_parameters(
      dict(
          testcase_name='one_wind_component',
          drop='v_component_of_wind',
          extra=None,
          regex='must include both',
      ),
      dict(
          testcase_name='unknown_key',
          drop=None,
          extra='not_a_state_variable',
          regex='not in the model state',
      ),
  )
  def test_invalid_correction_keys_raise(self, drop, extra, regex):
    source = _source()
    model = _build(
        False,
        source=source,
        edit_correction=lambda c: _EditedCorrection(c, drop, extra),
    )
    grids = test_utils.small_grids(False)
    with self.assertRaisesRegex(ValueError, regex):
      model.initial_state(
          _source_inputs(grids, source),
          _forcings(grids),
          cx.field(jax.random.key(0)),
      )

  def test_sources_with_same_data_key_raise(self):
    config = dataclasses.replace(
        _config(False),
        assimilation_sources={'a': _source().config, 'b': _source().config},
    )
    with self.assertRaisesRegex(ValueError, 'distinct datasets'):
      _assemble(config, _components)

  def test_nondim_data_key_raises(self):
    with self.assertRaisesRegex(ValueError, 'physical units'):
      initializers.AssimilationSourceConfig(data_key='nondim_era5')

  def test_empty_pressure_levels_raises(self):
    with self.assertRaisesRegex(ValueError, 'must not be empty'):
      initializers.AssimilationSourceConfig(pressure_levels=[])


def _build_coupled(remat: model_lib.Remat = 'none', with_water_budget=True):
  return _assemble(
      _config(separate_dycore=False, remat=remat),
      functools.partial(
          _coupled_components, with_water_budget=with_water_budget
      ),
  )


def _coupled_queries(grids) -> typing.Queries:
  grid = grids.model.lon_lat_grid
  return {
      'nondim_surface': {_EVAPORATION: grid, 'precipitation': grid},
      'nondim_precip': {k: grid for k in _INTERVAL_KEYS},
      'nondim_diagnostics': {_P_PLUS_E: grid},
  }


class CoupledTest(parameterized.TestCase):
  """Tests of components coupled through the water budget and randomness."""

  @parameterized.named_parameters(
      dict(testcase_name='no_remat', remat='none'),
      dict(testcase_name='remat_timestep', remat='timestep'),
  )
  def test_matches_reference_model(self, remat):
    model = _build_coupled(remat)
    grids = test_utils.small_grids(False)
    components = _reference_coupled_components(
        grids, model.timesteps, test_utils.SIM_UNITS
    )
    reference = _reference_model(model, remat, components=components)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    _init_reference_physics(reference, rng)
    # Shared random fields each split their key again, like components with
    # random fields of their own.
    [grf_rng] = cx.cmap(lambda k: tuple(jax.random.split(k, 1)))(
        demo_test_utils.model_rngs(rng).shared
    )
    demo_test_utils.sample_random_processes(
        components.operators['surface'], grf_rng
    )
    reference.update_dynamic_inputs(forcings)
    reference.assimilate(inputs)

    queries = _coupled_queries(grids)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )
        _assert_fields_equal(
            self,
            model.physics_step.diagnostic_values(state.physics_step),
            reference.diagnostic_values(),
        )
        actual_obs = model.observe(state, queries, forcings)
        expected_obs = reference.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual_obs[k], expected_obs[k])

  def test_accumulation_accumulates(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    state = model.step(_initial_state(model, grids), _forcings(grids))
    values = model.physics_step.diagnostic_values(state.physics_step)
    for k in _INTERVAL_KEYS:
      with self.subTest(k):
        self.assertGreater(np.abs(np.asarray(values[k].data)).max(), 0)

  def test_constraint_binds(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = model.step(_initial_state(model, grids), forcings)
    surface = model.observe(state, _coupled_queries(grids), forcings)[
        'nondim_surface'
    ]
    p_plus_e = np.asarray(
        model.physics_step.diagnostic_values(state.physics_step)[_P_PLUS_E].data
    )
    evaporation = np.asarray(surface[_EVAPORATION].data)
    # Precipitation is computed as P+E minus evaporation, so the sum differs
    # from P+E only by float32 rounding, which scales with the larger terms
    # rather than with P+E itself.
    scale = max(np.abs(evaporation).max(), np.abs(p_plus_e).max())
    atol = 4 * np.finfo(np.float32).eps * scale
    np.testing.assert_allclose(
        evaporation + np.asarray(surface['precipitation'].data),
        p_plus_e,
        rtol=0,
        atol=atol,
    )
    self.assertTrue((evaporation <= 0).all())
    # Both branches of the constraint occur.
    self.assertTrue((evaporation == np.minimum(p_plus_e, 0)).any())
    self.assertTrue((evaporation < np.minimum(p_plus_e, 0)).any())

  def test_gradient_reaches_accumulation_operator(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    queries = {'nondim_precip': {_INTERVAL_KEYS[1]: grids.model.lon_lat_grid}}

    def loss(model):
      observed = model.observe(model.step(state, forcings), queries, forcings)
      return (observed['nondim_precip'][_INTERVAL_KEYS[1]].data ** 2).sum()

    # The precipitation operator depends on the surface operator's parameter
    # only through the accumulation calling the same operator, whose
    # parameter is listed once, under the first path to it.
    water_budget = model.physics_step.water_budget
    assert water_budget is not None and water_budget.accumulation is not None
    self.assertIs(
        water_budget.accumulation.evaporation_operator,
        model.operators['surface'],
    )
    grads = nnx.grad(loss)(model)
    scale_grad = grads['operators']['surface']['network']['scale']
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)

  def test_step_and_observe_leave_model_unchanged(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    before = _model_values(model)
    state = model.step(_initial_state(model, grids), forcings)
    model.observe(state, _coupled_queries(grids), forcings)
    _assert_trees_equal(_model_values(model), before)

  def test_constraint_without_water_budget_raises(self):
    model = _build_coupled(with_water_budget=False)
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    queries = {'nondim_surface': {_EVAPORATION: grids.model.lon_lat_grid}}
    with self.assertRaisesRegex(ValueError, 'needs diagnostic'):
      model.observe(state, queries, forcings)

  def test_accumulation_operator_with_own_randomness_raises(self):
    grids = test_utils.small_grids(False)
    surface = operators_lib.SurfaceOperator(
        network=_EditedRandomness(_SurfaceNetwork(grids.model)),
        standardization=transforms.Identity(),
        water_budget_constraint=None,
    )
    parts = _config(separate_dycore=False)._build_parts(
        parallelism.Mesh(),
        test_utils.model_data(grids.model.lon_lat_grid),
        nnx.Rngs(0),
    )
    config = water_budget_lib.WaterBudgetConfig(
        water_budget_lib.AccumulationConfig(
            operator='surface', intervals={_INTERVAL: '1h'}, resolution='1h'
        )
    )
    with self.assertRaisesRegex(ValueError, 'random fields of its own'):
      config.build(parts.feature_parts, {'surface': surface})


class _EditedRandomness(nnx.Module):
  """A component given a random field of its own, which it does not read."""

  def __init__(self, component):
    self.component = component
    grids = test_utils.small_grids(False)
    self.randomness = nnx.data({
        'own': _random_field(
            grids.model.lon_lat_grid,
            **_grf_kwargs(
                grids.model,
                np.timedelta64(1, 'h'),
                test_utils.SIM_UNITS,
                1,
            ),
        )
    })

  @property
  def forcing_reads(self):
    return self.component.forcing_reads

  def __call__(self, inputs, forcing_values, samples):
    return self.component(inputs, forcing_values, samples)


def _water_budget(**accumulation):
  """The demo's water budget, with `accumulation` options replaced."""
  config = copy.deepcopy(demo_test_utils.MODEL_CONFIG['water_budget'])
  config['accumulation'] |= accumulation
  return config


def _operators(**surface):
  """The demo's operators, with surface operator options replaced."""
  operators = copy.deepcopy(demo_test_utils.MODEL_CONFIG['operators'])
  operators['era5:surface']['config'] |= surface
  return operators


class ModelConfigTest(absltest.TestCase):

  def test_accumulation_observed_as_operator_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['era5:surface'\] are used"):
      demo_test_utils.model_config(
          water_budget=_water_budget(observed_as='era5:surface')
      )

  def test_reserved_operator_key_raises_at_config(self):
    for key in ('diagnostics', 'nondim_precip'):
      with self.subTest(key):
        with self.assertRaisesRegex(ValueError, 'must not start with'):
          demo_test_utils.model_config(
              water_budget=_water_budget(observed_as=key)
          )

  def test_operator_at_prognostics_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['era5:pressure'\] are used"):
      demo_test_utils.model_config(prognostics_data_key='era5:pressure')

  def test_constraint_without_water_budget_raises(self):
    with self.assertRaisesRegex(ValueError, 'needs `water_budget`'):
      demo_test_utils.model_config(water_budget=None)

  def test_accumulation_of_unknown_operator_raises(self):
    with self.assertRaisesRegex(ValueError, "reads operator 'missing'"):
      demo_test_utils.model_config(
          water_budget=_water_budget(operator='missing')
      )

  def test_accumulation_operator_with_own_randomness_raises(self):
    with self.assertRaisesRegex(ValueError, 'random fields of its own'):
      demo_test_utils.model_config(
          operators=_operators(randomness={'own_grf': {}})
      )

  def test_unknown_shared_randomness_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Operator 'era5:surface' reads shared randomness"
    ):
      demo_test_utils.model_config(
          operators=_operators(shared_randomness=['missing'])
      )

  def test_build_leaves_model_free_of_simulation_state(self):
    config = demo_test_utils.model_config()
    model = config.build(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    self.assertEmpty(
        nnx.to_flat_state(
            nnx.state(model, (typing.SimulationVariable, typing.DynamicInput))
        )
    )


class DemoConfigTest(absltest.TestCase):
  """Tests that the demo config builds the demo model."""

  @pytest.mark.slow
  def test_matches_demo_model(self):
    reference = demo_test_utils.calibrated_reference_model()
    model = demo_test_utils.plus_model(reference)

    grids = demo_test_utils.grids()
    # coordax fields hold jax_datetime values, but its signature omits them.
    time = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(
            grids.model.lon_lat_grid,
            coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS),
            time,
        )
    }
    forcings = demo_test_utils.forcings()
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    demo_test_utils.init_reference_random_processes(reference, rng)
    reference.update_dynamic_inputs(forcings)
    reference.assimilate(inputs)
    _assert_fields_equal(
        self, state.prognostics, reference.prognostics.get_value()
    )

    grid = grids.model.lon_lat_grid
    pressure = cx.coords.compose(
        coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS), grid
    )
    queries: typing.Queries = {
        'era5:pressure': {k: pressure for k in demo.CORE_PRESSURE_VARS},
        'era5:surface': {k: grid for k in demo.CORE_SURFACE_VARS},
        'era5:precip': {
            f'{k}_6hr': grid
            for k in ('total_precipitation', 'total_evaporation')
        },
    }
    for step in range(2):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )
        actual = model.observe(state, queries, forcings)
        expected = reference.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual[k], expected[k])

  def test_full_resolution_matches_demo_structure(self):
    # `plus_model` raises unless the variables of the two models agree in
    # paths, types and shapes.
    config = dacite.from_dict(
        model_lib.ModelConfig,
        demo_test_utils.demo_training()['model'],
        config=dacite.Config(strict=True),
    )
    data = test_utils.model_data(
        coordinates.LonLatGrid.TL63(), make_demo_model_data.scale_tables()
    )
    demo_test_utils.plus_model(demo.construct_model(), config, data)


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
