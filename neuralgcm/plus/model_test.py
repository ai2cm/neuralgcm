"""Equivalence tests of `Model` against the reference hybrid model."""

from collections.abc import Sequence
import copy
import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import chex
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
from neuralgcm.plus import fixers
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import initializers
from neuralgcm.plus import learned_physics
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import networks
from neuralgcm.plus import operators as operators_lib
from neuralgcm.plus import orography
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus import water_budget as water_budget_lib
from neuralgcm.plus.scripts import make_demo_model_data
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
import pytest
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import fixers as atm_fixers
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
import yaml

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
# themselves, and components of `Model`, given forcing values and samples of
# the model's random fields. Each pair shares the function computing its
# outputs from those inputs.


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
  return random_fields_lib.RandomField(
      grf_cls.with_range_of_scales(**kwargs), coord
  )


def _reference_sst(ylm_map):
  return dynamic_io.DynamicInputSlice(
      keys_to_coords={_SST: ylm_map.lon_lat_grid}, observation_key=_FORCING_KEY
  )


def _sst_read(ylm_map):
  return forcings_lib.ForcingRead(_FORCING_KEY, {_SST: ylm_map.lon_lat_grid})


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

  def __init__(self, ylm_map):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(-1e-6))
    self.random_fields = (_PHYSICS_GRF,)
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

  def __init__(self, ylm_map, levels):
    self.ylm_map = ylm_map
    self.levels = levels
    self.scale = nnx.Param(jnp.array(1e-2))
    self.random_fields = (_CORRECTION_GRF,)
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
  def random_fields(self):
    return self.correction.random_fields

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
  """Predicts evaporation from surface pressure, a random field and SST."""

  def __init__(self, ylm_map):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(3e-5))
    self.norm = _calibrated_norm(ylm_map.lon_lat_grid)
    self.random_fields = (_SHARED_GRF,)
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


def _toy_random_field(context, coord, n_fields):
  """A random field like `_reference_grf`, sampled on `coord`."""
  kwargs = _grf_kwargs(
      context.grids.model, context.physics_timestep, context.sim_units, n_fields
  )
  return _random_field(coord, **kwargs)


def _components(
    context,
    with_correction=False,
    correction_timedelta=None,
    edit_correction=None,
):
  """Toy components of `Model` equal to those of `_reference_components`."""
  grids = context.grids
  ylm_grid = grids.model.ylm_grid
  random_fields = {_PHYSICS_GRF: _toy_random_field(context, ylm_grid, 2)}
  corrections: dict[str, initializers.AssimilationCorrection] = {}
  if with_correction:
    correction = _Correction(grids.model, grids.levels)
    if edit_correction is not None:
      correction = edit_correction(correction)
    corrections[_SOURCE] = initializers.AssimilationCorrection(
        correction, _timedelta_coord(correction_timedelta)
    )
    random_fields[_CORRECTION_GRF] = _toy_random_field(context, ylm_grid, 1)
  return model_lib.ModelComponents(
      learned_physics=_Physics(grids.model),
      water_budget=None,
      tendency_fixers=[],
      state_fixers=[],
      operators={},
      assimilation_corrections=corrections,
      random_fields=random_fields,
  )


def _coupled_components(context, with_water_budget=True):
  """Toy components equal to those of `_reference_coupled_components`.

  Args:
    context: Build context of the model.
    with_water_budget: Whether the model diagnoses the water budget, which
      the surface operator's constraint reads, and accumulates precipitation
      and evaporation, which the precipitation operator observes.

  Returns:
    The components.
  """
  grids = context.grids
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
    ).build(context, operators)
    assert water_budget.accumulation is not None
    operators['precip'] = operators_lib.DiagnosticsOperator(
        water_budget.accumulation.value_names
    )
  return model_lib.ModelComponents(
      learned_physics=_Physics(grids.model),
      water_budget=water_budget,
      tendency_fixers=[],
      state_fixers=[],
      operators=operators,
      assimilation_corrections={},
      random_fields={
          _PHYSICS_GRF: _toy_random_field(context, grids.model.ylm_grid, 2),
          _SHARED_GRF: _toy_random_field(context, grid, 2),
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
  context = config.build_context(
      parallelism.Mesh(),
      test_utils.model_data(
          test_utils.small_grids(separate_dycore).model.lon_lat_grid
      ),
      nnx.Rngs(0),
  )
  return config.assemble(context, components(context))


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
    model,
    remat: model_lib.Remat = 'none',
    source=None,
    components=None,
    step_start_diagnostics=None,
    tendency_fixers=(),
    state_fixers=(),
):
  """The reference model with the same components and settings as `model`.

  Args:
    model: Model whose settings to use.
    remat: Remat setting of `model`, mapped to the reference's remat flags.
    source: Assimilation source of `model`, if any.
    components: Components of the reference, by default those of
      `_reference_components`.
    step_start_diagnostics: Diagnostics of the reference's prognostics at
      the start of every atmosphere step, by name.
    tendency_fixers: Tendency fixers of the reference.
    state_fixers: State fixers of the reference.

  Returns:
    The reference model.
  """
  dycore = model.atmosphere_step.dycore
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
      step_start_diagnostics=step_start_diagnostics or {},
      tendency_fixers=tendency_fixers,
      state_fixers=state_fixers,
      # dict is invariant, and terrax types this with its operator Protocol.
      operators=components.operators,  # pyrefly: ignore[bad-argument-type]
      remat_substep=(remat == 'atmosphere_step'),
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


def _sample_reference(rng, modules):
  """Samples random processes of the reference as `Model.initial_state` does.

  Args:
    rng: The key given to `Model.initial_state`.
    modules: The reference module holding the random process of each of the
      model's random fields, by name of the field in the model's order.
  """
  keys = demo_test_utils.random_field_rngs(rng, list(modules))
  for name, module in modules.items():
    demo_test_utils.sample_reference_process(module, keys[name])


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
          testcase_name='remat_atmosphere_step',
          separate_dycore=False,
          remat='atmosphere_step',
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
    _sample_reference(rng, {_PHYSICS_GRF: reference.learned_physics})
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
    _sample_reference(rng, {_PHYSICS_GRF: reference.learned_physics})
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
    scale_grad = grads['atmosphere_step']['learned_physics']['scale']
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

  def test_undeclared_random_field_raises(self):
    def components(context):
      built = _components(context)
      built.random_fields = {}
      return built

    with self.assertRaisesRegex(
        ValueError, rf"atmosphere step reads random fields \['{_PHYSICS_GRF}'\]"
    ):
      _assemble(_config(separate_dycore=False), components)

  def test_random_fields_advance_with_every_atmosphere_step(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    field = model.random_fields[_PHYSICS_GRF]
    expected = state.random_states[_PHYSICS_GRF]
    steps = (
        model.timesteps.num_aggregation_steps
        * model.timesteps.num_physics_steps
    )
    self.assertEqual(steps, 4)
    for _ in range(steps):
      expected = field.advanced_state(expected)
    state = model.step(state, _forcings(grids))
    actual = state.random_states[_PHYSICS_GRF]
    # The step counter and key are integers, so they are exact.
    np.testing.assert_array_equal(actual.rng_step.data, expected.rng_step.data)
    _assert_trees_equal(actual.state_rng, expected.state_rng)
    # The model step is compiled as a scan, which reorders floating point
    # operations, so the field agrees with eager advances only to round-off,
    # as in `test_jitted_step_matches_eager`.
    np.testing.assert_allclose(
        np.asarray(actual.core.data),
        np.asarray(expected.core.data),
        rtol=0,
        atol=1e-6 * np.abs(np.asarray(expected.core.data)).max(),
    )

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
    def components(context):
      built = _components(context)
      built.operators = {
          key: operators_lib.PrognosticsOperator(
              operator_utils.primitive_equations_state_operator(
                  context.grids.model
              )
          )
      }
      return built

    with self.assertRaisesRegex(ValueError, repr(key)):
      _assemble(_config(separate_dycore=False), components)


_DRY_AIR_MASS = 'global_dry_air_mass'
_DRY_AIR_MASS_FIXER = fixers.StateFixerSelector(_DRY_AIR_MASS)


class _MassSource(nnx.Module):
  """Learned physics raising surface pressure 1% and humidity 10% per 2h."""

  def __init__(self, ylm_map, sim_units):
    self.ylm_map = ylm_map
    self.rate = 1 / sim_units.nondimensionalize_timedelta64(
        np.timedelta64(2, 'h')
    )
    self.random_fields = ()
    self.forcing_reads = ()

  def __call__(self, inputs, forcing_values, samples):
    del forcing_values, samples  # unused
    tendencies = {k: 0 * v for k, v in inputs.items() if k != 'time'}
    lon_lat_grid = self.ylm_map.lon_lat_grid
    tendencies['log_surface_pressure'] = self.ylm_map.to_modal(
        cx.field(jnp.full(lon_lat_grid.shape, 0.01 * self.rate), lon_lat_grid)
    )
    tendencies['specific_humidity'] = (
        0.1 * self.rate * inputs['specific_humidity']
    )
    return tendencies


class _PrognosticsOnly(nnx.Module):
  """Calls `extract` with the prognostics only.

  The reference calls step start diagnostics with the prognostics both as
  `inputs` and as `prognostics=`, which `ExtractColumnDryAirMass` names its
  first argument.
  """

  def __init__(self, extract):
    self.extract = extract

  def __call__(self, inputs, *args, **kwargs):
    del args, kwargs  # unused
    return self.extract(inputs)


def _build_with_state_fixers(
    separate_dycore, state_fixers, learned_physics=None
):
  """`_build` with `state_fixers` and optionally other learned physics.

  Args:
    separate_dycore: Whether the dycore has its own grid.
    state_fixers: Selectors of the state fixers of the model.
    learned_physics: Builds learned physics from grids and sim units, by
      default those of `_components`.

  Returns:
    The model.
  """
  config = dataclasses.replace(
      _config(separate_dycore), state_fixers=state_fixers
  )

  def components(context):
    built = _components(context)
    built.state_fixers = [
        f.build(context, built.operators) for f in state_fixers
    ]
    if learned_physics is not None:
      built.learned_physics = learned_physics(context.grids, context.sim_units)
    return built

  return _assemble(config, components, separate_dycore)


def _global_dry_air_mass(prognostics, grids):
  """Global dry air mass of nondimensional `prognostics` on sigma levels."""
  to_nodal = grids.model.to_nodal
  surface_pressure = np.exp(to_nodal(prognostics['log_surface_pressure']).data)
  humidity = to_nodal(prognostics['specific_humidity']).data
  thickness = np.diff(grids.levels.boundaries)
  column = (
      surface_pressure
      * np.einsum('k,kxy->xy', thickness, 1 - humidity)
      / test_utils.SIM_UNITS.gravity_acceleration
  )
  grid = grids.model.lon_lat_grid
  return grid.integrate(cx.field(column, grid), radius=1.0).data


class StateFixerTest(absltest.TestCase):

  def test_dry_air_mass_fixer_matches_reference_model(self):
    self._check_dry_air_mass_fixer_matches_reference_model(False)

  @pytest.mark.slow
  def test_dry_air_mass_fixer_matches_reference_model_separate_dycore(self):
    # The state is mapped back to the model grid before the fixer runs.
    self._check_dry_air_mass_fixer_matches_reference_model(True)

  def _check_dry_air_mass_fixer_matches_reference_model(self, separate_dycore):
    model = _build_with_state_fixers(separate_dycore, [_DRY_AIR_MASS_FIXER])
    grids = test_utils.small_grids(separate_dycore)
    args = (grids.model, grids.levels, test_utils.SIM_UNITS)
    # The reference reads dry air mass at the start of a step from a step
    # start diagnostic, which plus computes within the fixer.
    # Both use the same terrax fixer, with the moisture species set by the
    # same workaround; `test_dry_air_mass_fixer_conserves_global_dry_air_mass`
    # checks the species independently. Once the workaround is removed, the
    # reference should pass `moisture_species` to `GlobalDryAirMassFixer`.
    reference = _reference_model(
        model,
        step_start_diagnostics={
            'dry_air_mass': diagnostics.InstantDiagnostic(
                _PrognosticsOnly(
                    atm_diagnostics.ExtractColumnDryAirMass(
                        *args, moisture_species=test_utils.TRACER_NAMES
                    )
                ),
                {'column_dry_air_mass': grids.model.lon_lat_grid},
            )
        },
        state_fixers=[
            fixers._terrax_dry_air_mass_fixer(*args, test_utils.TRACER_NAMES)
        ],
    )
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    _sample_reference(rng, {_PHYSICS_GRF: reference.learned_physics})
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )

  def test_dry_air_mass_fixer_conserves_global_dry_air_mass(self):
    grids = test_utils.small_grids(False)

    def mass_change(state_fixers):
      model = _build_with_state_fixers(
          False,
          state_fixers,
          lambda grids, sim_units: _MassSource(grids.model, sim_units),
      )
      state = _initial_state(model, grids)
      start = _global_dry_air_mass(state.prognostics, grids)
      state = model.step(state, _forcings(grids))
      return _global_dry_air_mass(state.prognostics, grids) / start - 1

    # Without the fixer, surface pressure rises 1% and humidity, of order
    # 3e-3, by 10%, changing dry air mass by about 1%.
    self.assertGreater(abs(mass_change([])), 5e-3)
    # The fixer restores dry air mass at each of the 4 atmosphere steps. A
    # float32 rounding (relative 1.2e-7) of log surface pressure, about 11.5
    # in Pa, changes mass by about 1.4e-6 relative, and the fixer and this
    # measurement each round it a few times per step. 3e-5 allows about 20
    # such roundings, and is ten times below the change of the humidity
    # alone, 3e-4, which a fixer ignoring humidity would leave.
    self.assertLess(abs(mass_change([_DRY_AIR_MASS_FIXER])), 3e-5)


_FLUXES = 'fluxes'
_ENERGY_BALANCE = fixers.TendencyFixerSelector(
    'temperature_energy_balance', {'operator': _FLUXES}
)
# Energy fluxes in W m-2, positive downward as in ERA5, of the order of
# global means.
_FLUX_WATTS = {
    'top_net_solar_radiation': 300.0,
    'top_net_thermal_radiation': -240.0,
    'surface_net_solar_radiation': 160.0,
    'surface_net_thermal_radiation': -60.0,
    'surface_sensible_heat_flux': -20.0,
    'surface_latent_heat_flux': -80.0,
}


def _hourly_accumulation(watts, sim_units):
  """Nondimensional accumulation over one hour of a flux of `watts` W m-2."""
  return sim_units.nondimensionalize(
      watts * 3600 * typing.units.J / typing.units.m**2
  )


class _Fluxes(transforms.TransformABC):
  """Energy fluxes, accumulated over an hour, scaled by surface pressure."""

  def __init__(self, ylm_map, sim_units, watts, scale):
    self.ylm_map = ylm_map
    self.amounts = tuple(
        (k, float(_hourly_accumulation(w, sim_units))) for k, w in watts.items()
    )
    self.scale = nnx.Param(jnp.array(scale))

  def __call__(self, inputs):
    grid = self.ylm_map.lon_lat_grid
    lsp = jnp.asarray(
        self.ylm_map.to_nodal(inputs['log_surface_pressure']).data
    )
    shape = 1 + self.scale.get_value() * (lsp - lsp.mean())
    return {k: cx.field(a * shape, grid) for k, a in self.amounts}


def _flux_operator(grids, sim_units, watts=None, scale=0.1):
  """A terrax operator observing `_Fluxes` of the prognostics."""
  return observation_operators.TransformObservationOperator(
      _Fluxes(grids.model, sim_units, watts or _FLUX_WATTS, scale)
  )


def _with_tendency_fixers(components, tendency_fixers, **flux_kwargs):
  """`components` with a flux operator `_FLUXES` and `tendency_fixers`.

  Args:
    components: Builds components of the model from its build context.
    tendency_fixers: Selectors of the tendency fixers of the model.
    **flux_kwargs: Options of `_flux_operator`.

  Returns:
    A function building the components from the build context.
  """

  def build(context):
    built = components(context)
    built.operators[_FLUXES] = operators_lib.PrognosticsOperator(
        _flux_operator(context.grids, context.sim_units, **flux_kwargs)
    )
    built.tendency_fixers = [
        f.build(context, built.operators) for f in tendency_fixers
    ]
    return built

  return build


class _UniformHeating(nnx.Module):
  """Learned physics heating every level at a fixed nondimensional rate."""

  def __init__(self, ylm_map, levels, rate):
    self.ylm_map = ylm_map
    self.levels = levels
    self.rate = rate
    self.random_fields = ()
    self.forcing_reads = ()

  def __call__(self, inputs, forcing_values, samples):
    del forcing_values, samples  # unused
    tendencies = {k: 0 * v for k, v in inputs.items() if k != 'time'}
    volume = cx.coords.compose(self.levels, self.ylm_map.lon_lat_grid)
    heating = cx.field(jnp.full(volume.shape, self.rate), volume)
    tendencies['temperature'] += self.ylm_map.to_modal(heating)
    return tendencies


def _heating_components(rate):
  """Builds components with learned physics heating uniformly at `rate`."""

  def components(context):
    grids = context.grids
    return model_lib.ModelComponents(
        learned_physics=_UniformHeating(grids.model, grids.levels, rate),
        water_budget=None,
        tendency_fixers=[],
        state_fixers=[],
        operators={},
        assimilation_corrections={},
        random_fields={},
    )

  return components


class TendencyFixerTest(absltest.TestCase):

  def test_energy_balance_matches_reference_model(self):
    model = _assemble(
        _config(False), _with_tendency_fixers(_components, [_ENERGY_BALANCE])
    )
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS
    # The reference computes the imbalance in an energy residuals tendency
    # diagnostic, which plus computes within the fixer, from the same terrax
    # modules with the same parameters and orography.
    components = _reference_components(
        grids, model.timesteps, sim_units, with_correction=False
    )
    flux_operator = _flux_operator(grids, sim_units)
    components.operators[_FLUXES] = flux_operator
    orographies = orography.OrographyConfig().build(
        grids,
        test_utils.model_data(grids.model.lon_lat_grid),
        sim_units,
        nnx.Rngs(0),
    )
    grid = grids.model.lon_lat_grid
    components.tendency_diagnostics['energy'] = diagnostics.InstantDiagnostic(
        atm_diagnostics.ExtractEnergyResiduals(
            ylm_map=grids.model,
            levels=grids.levels,
            sim_units=sim_units,
            model_orography=orographies.model,
            observation_operator=flux_operator,
            energy_fluxes_query={k: grid for k in _FLUX_WATTS},
        ),
        {'imbalance': grid},
    )
    reference = _reference_model(
        model,
        components=components,
        tendency_fixers=[
            atm_fixers.TemperatureAdjustmentForEnergyBalance(
                ylm_map=grids.model, levels=grids.levels, sim_units=sim_units
            )
        ],
    )
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    _sample_reference(rng, {_PHYSICS_GRF: reference.learned_physics})
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )

  def test_energy_balance_heats_columns_by_imbalance(self):
    # With constant surface pressure p_s and no other tendencies, the
    # imbalance of each column is the net flux into it, F. Heating the column
    # uniformly at rate h changes its energy at Cp h p_s / g, so the fixer
    # must heat at h = F g / (Cp p_s), here 1 K per hour.
    sim_units = test_utils.SIM_UNITS
    grids = test_utils.small_grids(False)
    config = dataclasses.replace(
        _config(False),
        timesteps=timesteps.TimestepsConfig(
            timestep='1h',
            aggregate_every='1h',
            physics_timestep='1h',
            dycore_substeps=2,
        ),
    )
    surface_pressure = sim_units.nondimensionalize(1e5 * typing.units.Pa)
    kelvin = sim_units.nondimensionalize(1.0 * typing.units.K)
    hour = sim_units.nondimensionalize_timedelta64(np.timedelta64(1, 'h'))
    rate = kelvin / hour
    flux = (
        rate * sim_units.Cp * surface_pressure / sim_units.gravity_acceleration
    )
    watts = {k: 0.0 for k in _FLUX_WATTS}
    watts['top_net_solar_radiation'] = float(
        flux / _hourly_accumulation(1.0, sim_units) * hour
    )

    def temperature(heating_rate, tendency_fixers):
      model = _assemble(
          config,
          _with_tendency_fixers(
              _heating_components(heating_rate),
              tendency_fixers,
              watts=watts,
              scale=0.0,
          ),
      )
      inputs = _inputs(grids)
      lsp = cx.field(
          jnp.full(grids.model.lon_lat_grid.shape, jnp.log(surface_pressure)),
          grids.model.lon_lat_grid,
      )
      inputs['nondim_atmosphere_prognostics']['log_surface_pressure'] = (
          grids.model.to_modal(lsp)
      )
      forcings = _forcings(grids)
      state = model.initial_state(inputs, forcings, cx.field(jax.random.key(0)))
      state = model.step(state, forcings)
      nodal = grids.model.to_nodal(state.prognostics['temperature'])
      return np.asarray(nodal.data) / kelvin

    fixed = temperature(0.0, [_ENERGY_BALANCE])
    heated = temperature(rate, [])
    unheated = temperature(0.0, [])
    # Without heating, temperature differs by about 1 K.
    self.assertGreater(np.abs(heated - unheated).max(), 0.5)
    # The two runs differ only in roundings of the heating rate, of relative
    # size 1e-7, and of temperature, up to about 310 K at float32 spacing
    # 3e-5 K, each propagated through the dynamical core's substeps. 5e-4 K
    # allows about 16 such roundings, and is 2000 times below the heating.
    np.testing.assert_allclose(fixed, heated, rtol=0, atol=5e-4)


_GLOBAL_ENERGY = fixers.StateFixerSelector(
    'global_energy', {'operator': _FLUXES}
)
# Net flux into every column of 600 W m-2, large enough that a model without
# the fixer misses the budget by far more than float32 rounding.
_STRONG_FLUX_WATTS = {k: 0.0 for k in _FLUX_WATTS} | {
    'top_net_solar_radiation': 600.0
}


def _hourly_physics_config():
  """`_config(False)` with one-hour physics steps, as the energy fixer needs."""
  return dataclasses.replace(
      _config(False),
      timesteps=timesteps.TimestepsConfig(
          timestep='2h',
          aggregate_every='1h',
          physics_timestep='1h',
          dycore_substeps=2,
      ),
  )


def _build_with_global_energy(
    state_fixers, watts=None, flux_scale=0.1, components=_components
):
  """Builds `_hourly_physics_config` with a flux operator `_FLUXES`.

  Args:
    state_fixers: Selectors of the state fixers of the model.
    watts: Energy fluxes of the operator in W m-2, by default `_FLUX_WATTS`.
    flux_scale: Scale of the operator's dependence on surface pressure.
    components: Builds the components of the model from its build context.

  Returns:
    The model and its build context.
  """
  config = _hourly_physics_config()
  context = config.build_context(
      parallelism.Mesh(),
      test_utils.model_data(test_utils.small_grids(False).model.lon_lat_grid),
      nnx.Rngs(0),
  )
  built = components(context)
  built.operators[_FLUXES] = operators_lib.PrognosticsOperator(
      _flux_operator(context.grids, context.sim_units, watts, flux_scale)
  )
  built.state_fixers = [f.build(context, built.operators) for f in state_fixers]
  return config.assemble(context, built), context


def _global_energy(prognostics, context):
  """Global integral of the column energy of nondimensional `prognostics`.

  Column energy is p_s Φ_s / g + (p_s / g) Σ_k Δσ_k (Cp T + Lv q + k), with
  surface geopotential Φ_s and kinetic energy per unit mass k. A float64
  reference written from this formula, for sigma levels and without cloud
  ice.

  Args:
    prognostics: Prognostics on sigma levels.
    context: Build context of the model, for its grids, sim units and
      orography.

  Returns:
    The global integral, in float64.
  """
  grids, sim_units = context.grids, context.sim_units
  to_nodal = grids.model.to_nodal
  nodal = lambda k: np.asarray(to_nodal(prognostics[k]).data, np.float64)
  surface_pressure = np.exp(nodal('log_surface_pressure'))
  winds = transforms.VelocityFromDivCurl(grids.model)(
      {k: prognostics[k] for k in ('vorticity', 'divergence')}
  )
  kinetic = 0.5 * sum(
      np.asarray(w.data, np.float64) ** 2 for w in winds.values()
  )
  g = sim_units.gravity_acceleration
  integrand = (
      sim_units.Cp * nodal('temperature')
      + sim_units.Lv * nodal('specific_humidity')
      + kinetic
  )
  thickness = np.diff(grids.levels.boundaries)
  surface_geopotential = g * np.asarray(
      context.orography.model.nodal_orography.data, np.float64
  )
  column = (
      surface_pressure * surface_geopotential
      + surface_pressure * np.einsum('k,kxy->xy', thickness, integrand)
  ) / g
  grid = grids.model.lon_lat_grid
  return float(grid.integrate(cx.field(column, grid), radius=1.0).data)


class GlobalEnergyFixerTest(absltest.TestCase):

  def test_matches_reference_model(self):
    model, _ = _build_with_global_energy([_GLOBAL_ENERGY])
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS
    # The reference reads the budget at the start of a step from a step start
    # diagnostic, which plus computes within the fixer. Its modules are built
    # from terrax directly, with the same parameters and orography.
    components = _reference_components(
        grids, model.timesteps, sim_units, with_correction=False
    )
    flux_operator = _flux_operator(grids, sim_units)
    components.operators[_FLUXES] = flux_operator
    orographies = orography.OrographyConfig().build(
        grids,
        test_utils.model_data(grids.model.lon_lat_grid),
        sim_units,
        nnx.Rngs(0),
    )
    args = (grids.model, grids.levels, sim_units, orographies.model)
    grid = grids.model.lon_lat_grid
    reference = _reference_model(
        model,
        components=components,
        step_start_diagnostics={
            'energy_budget': diagnostics.InstantDiagnostic(
                atm_diagnostics.ExtractColumnEnergyBudget(
                    *args,
                    observation_operator=flux_operator,
                    energy_fluxes_query={k: grid for k in _FLUX_WATTS},
                    dt=np.timedelta64(1, 'h'),
                ),
                {k: grid for k in ('column_energy', 'column_energy_budget')},
            )
        },
        state_fixers=[atm_fixers.GlobalEnergyFixer(*args)],
    )
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    _sample_reference(rng, {_PHYSICS_GRF: reference.learned_physics})
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )

  def test_global_energy_follows_budget(self):
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS

    def budget_miss(state_fixers):
      """Relative miss of the global energy budget over one model step."""
      # Learned physics without tendencies leaves the dynamical core, which
      # conserves energy closely, as the only other change of energy.
      model, context = _build_with_global_energy(
          state_fixers,
          _STRONG_FLUX_WATTS,
          flux_scale=0.0,
          components=_heating_components(0.0),
      )
      state = _initial_state(model, grids)
      start = _global_energy(state.prognostics, context)
      state = model.step(state, _forcings(grids))
      end = _global_energy(state.prognostics, context)
      # A step of 2 hours is 2 atmosphere steps, over which the budget adds
      # the net flux into every column for 2 hours.
      grid = grids.model.lon_lat_grid
      area = grid.integrate(cx.field(np.ones(grid.shape), grid), radius=1.0)
      flux = (
          2
          * float(_hourly_accumulation(600.0, sim_units))
          * float(np.asarray(area.data))
      )
      return (end - (start + flux)) / start

    # The flux adds 1.5e-3 of global energy, which a model without the fixer
    # does not gain.
    self.assertGreater(abs(budget_miss([])), 5e-4)
    # Global energy, about 2.8e9 J m-2 per column, is computed and adjusted
    # in float32, of relative spacing 1.2e-7, from sums over levels and the
    # grid, at each of 2 atmosphere steps. 1e-5 allows about 80 such
    # roundings, and is 150 times below the flux, which a fixer ignoring it
    # would miss.
    self.assertLess(abs(budget_miss([_GLOBAL_ENERGY])), 1e-5)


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
    _sample_reference(
        rng,
        {
            _PHYSICS_GRF: reference.learned_physics,
            _CORRECTION_GRF: reference.assimilation_sources[_SOURCE].correction,
        },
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

  def test_state_holds_only_random_fields_read_after_initialization(self):
    source = _source()
    model = _build(False, source=source)
    grids = test_utils.small_grids(False)
    self.assertEqual(set(model.random_fields), {_PHYSICS_GRF, _CORRECTION_GRF})
    state = model.initial_state(
        _source_inputs(grids, source),
        _forcings(grids),
        cx.field(jax.random.key(0)),
    )
    # The correction's field is read once, to compute the initial state.
    self.assertEqual(set(state.random_states), {_PHYSICS_GRF})
    state = model.step(state, _forcings(grids))
    self.assertEqual(set(state.random_states), {_PHYSICS_GRF})

  def test_random_keys_follow_declared_order_after_clone(self):
    # nnx sorts the keys of a module's dicts when it clones or jits it, and
    # the declared order here, physics then correction, is not sorted. The
    # key of a random field must not change with it, or a jitted model would
    # sample its fields differently from the model that was built.
    source = _source()
    model = _build(False, source=source)
    self.assertNotEqual(list(model.random_fields), sorted(model.random_fields))
    grids = test_utils.small_grids(False)
    args = (
        _source_inputs(grids, source),
        _forcings(grids),
        cx.field(jax.random.key(0)),
    )
    _assert_trees_equal(
        nnx.clone(model).initial_state(*args), model.initial_state(*args)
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
  """Tests of components coupled through the water budget and a random field."""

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
    _sample_reference(
        rng,
        {
            _PHYSICS_GRF: reference.learned_physics,
            _SHARED_GRF: components.operators['surface'],
        },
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
            model.atmosphere_step.diagnostic_values(state.water_budget),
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
    values = model.atmosphere_step.diagnostic_values(state.water_budget)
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
        model.atmosphere_step.diagnostic_values(state.water_budget)[
            _P_PLUS_E
        ].data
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
    water_budget = model.atmosphere_step.water_budget
    assert water_budget is not None and water_budget.accumulation is not None
    self.assertIs(
        water_budget.accumulation.evaporation_operator,
        model.operators['surface'],
    )
    grads = nnx.grad(loss)(model)
    # The surface operator is shared with the accumulation, and nnx lists a
    # shared module under the first attribute path that reaches it.
    accumulation_grads = grads['atmosphere_step']['water_budget'][
        'accumulation'
    ]
    scale_grad = accumulation_grads['evaporation_operator']['network']['scale']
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


def _features_configs(config: dict, sections: Sequence[str]) -> list[dict]:
  """The `features` mappings of the learned components in `sections`."""
  found = []
  if 'learned_physics' in sections:
    found.append(config['learned_physics']['features'])
  if 'operators' in sections:
    found += [o['config']['features'] for o in config['operators'].values()]
  if 'assimilation_sources' in sections:
    found += [
        s['correction']['features']
        for s in config['assimilation_sources'].values()
    ]
  return found


def _without_groups(config: dict, sections: Sequence[str]) -> dict:
  """`config` whose components in `sections` read no feature group."""
  config = copy.deepcopy(config)
  # Operators of the demo share one `features` mapping, hence the default.
  for features in _features_configs(config, sections):
    features.pop('groups', None)
  return config


def _with_groups_listed(config: dict) -> dict:
  """`config` with each component's groups replaced by their feature names."""
  config = copy.deepcopy(config)
  groups = config.pop('feature_groups')
  sections = ('learned_physics', 'operators', 'assimilation_sources')
  for features in _features_configs(config, sections):
    if 'groups' in features:
      listed = [n for g in features.pop('groups') for n in groups[g]]
      features['names'] = listed + features.get('names', [])
  return config


_ENERGY_BALANCE_YAML = """
tendency_fixers:
  - type: temperature_energy_balance
    config: {operator: era5:surface}
"""


def _energy_balance_overrides():
  """Demo config overrides adding an energy balance fixer.

  The demo's surface operator also predicts the energy fluxes, which the
  fixer reads.
  """
  operators = _operators()
  variables = operators['era5:surface']['config']['variables']
  variables.extend(
      k for k in fixers.energy_flux_names(False, False) if k not in variables
  )
  return {
      'operators': operators,
      'tendency_fixers': [{
          'type': 'temperature_energy_balance',
          'config': {'operator': 'era5:surface'},
      }],
  }


_GLOBAL_ENERGY_YAML = """
state_fixers:
  - type: global_energy
    config: {operator: era5:surface}
"""


def _global_energy_overrides(operator='era5:surface'):
  """Demo config overrides adding a global energy fixer reading `operator`.

  The demo's surface operator also predicts the energy fluxes the fixer reads.
  """
  overrides = _energy_balance_overrides()
  del overrides['tendency_fixers']
  overrides['state_fixers'] = [
      {'type': 'global_energy', 'config': {'operator': operator}}
  ]
  return overrides


_DYCORE_WITHOUT_CONSERVATION = demo_test_utils.MODEL_CONFIG['dycore'] | {
    'conserve_global_mean': []
}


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

  def test_operator_reading_unknown_random_field_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Operator 'era5:surface' reads random fields \['missing'\]"
    ):
      demo_test_utils.model_config(
          operators=_operators(
              features={'names': ['lon_lat'], 'random_fields': ['missing']}
          )
      )

  def test_group_of_undeclared_feature_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Feature group 'common' lists features \['missing'\]"
    ):
      demo_test_utils.model_config(feature_groups={'common': ['missing']})

  def test_component_reading_removed_group_raises(self):
    # Every learned component of the demo reads the group `common`; each is
    # left as the only reader in turn.
    for reader, without_group in (
        ('Learned physics', ('operators', 'assimilation_sources')),
        (
            "Operator 'era5:pressure'",
            ('learned_physics', 'assimilation_sources'),
        ),
        (
            "Assimilation correction 'pressure'",
            ('learned_physics', 'operators'),
        ),
    ):
      with self.subTest(reader):
        config = _without_groups(demo_test_utils.MODEL_CONFIG, without_group)
        with self.assertRaisesRegex(
            ValueError, rf"{reader} reads feature groups \['common'\]"
        ):
          demo_test_utils.model_config(**config | {'feature_groups': {}})

  def test_feature_groups_read_as_listed_names(self):
    # A model whose components read a group has the parameters of one whose
    # components list the group's features by name.
    grouped = demo_test_utils.model_config()
    listed = demo_test_utils.model_config(
        **_with_groups_listed(demo_test_utils.MODEL_CONFIG)
    )
    data = demo_test_utils.model_data()
    states = [
        nnx.to_pure_dict(
            nnx.state(config.build(parallelism.Mesh(), data, nnx.Rngs(0)))
        )
        for config in (grouped, listed)
    ]
    chex.assert_trees_all_equal(*states)

  def test_component_reading_removed_random_field_raises(self):
    all_fields = demo_test_utils.MODEL_CONFIG['random_fields']
    for name, reader in (
        ('advance_grf', 'Learned physics'),
        ('observe_grf', "Operator 'era5:pressure'"),
        ('assimilate_grf', "Assimilation correction 'pressure'"),
    ):
      with self.subTest(name):
        fields = {k: v for k, v in all_fields.items() if k != name}
        with self.assertRaisesRegex(
            ValueError, rf"{reader} reads random fields \['{name}'\]"
        ):
          demo_test_utils.model_config(random_fields=fields)

  def test_config_without_state_fixers_has_none(self):
    self.assertNotIn('state_fixers', demo_test_utils.MODEL_CONFIG)
    self.assertEqual(demo_test_utils.model_config().state_fixers, [])

  def test_state_fixers_from_yaml(self):
    fixers_yaml = yaml.safe_load('state_fixers: [{type: global_dry_air_mass}]')
    config = demo_test_utils.model_config(
        dycore=_DYCORE_WITHOUT_CONSERVATION, **fixers_yaml
    )
    self.assertEqual([f.type for f in config.state_fixers], [_DRY_AIR_MASS])

  def test_unknown_state_fixer_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown State fixer type 'bogus'"):
      demo_test_utils.model_config(state_fixers=[{'type': 'bogus'}])

  def test_repeated_state_fixer_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"State fixers \['global_dry_air_mass'\] are given more"
    ):
      demo_test_utils.model_config(
          dycore=_DYCORE_WITHOUT_CONSERVATION,
          state_fixers=[{'type': _DRY_AIR_MASS}] * 2,
      )

  def test_dry_air_mass_fixer_with_conserved_surface_pressure_raises(self):
    # The demo's dynamical core holds the global mean of log surface pressure
    # fixed.
    self.assertIn(
        'log_surface_pressure',
        demo_test_utils.MODEL_CONFIG['dycore']['conserve_global_mean'],
    )
    with self.assertRaisesRegex(
        ValueError,
        "State fixer 'global_dry_air_mass' adjusts"
        r" \['log_surface_pressure'\].*use one or the other",
    ):
      demo_test_utils.model_config(state_fixers=[{'type': _DRY_AIR_MASS}])

  def test_config_without_tendency_fixers_has_none(self):
    self.assertNotIn('tendency_fixers', demo_test_utils.MODEL_CONFIG)
    self.assertEqual(demo_test_utils.model_config().tendency_fixers, [])

  def test_energy_balance_from_yaml(self):
    overrides = _energy_balance_overrides()
    del overrides['tendency_fixers']
    config = demo_test_utils.model_config(
        **overrides, **yaml.safe_load(_ENERGY_BALANCE_YAML)
    )
    self.assertEqual(
        [f.type for f in config.tendency_fixers], ['temperature_energy_balance']
    )

  def test_energy_balance_builds_from_config(self):
    config = demo_test_utils.model_config(**_energy_balance_overrides())
    data = demo_test_utils.model_data()
    # The demo's surface scale tables have only its thermal radiation flux,
    # whose scales stand in for the other fluxes'.
    scales = dict(data.scales)
    for name in ('surface_means', 'surface_stds'):
      table = scales[name]
      flux = table['top_net_thermal_radiation']
      scales[name] = table.assign(
          {k: flux for k in fixers.energy_flux_names(False, False)}
      )
    data = dataclasses.replace(data, scales=scales)
    model = config.build(parallelism.Mesh(), data, nnx.Rngs(0))
    self.assertLen(model.atmosphere_step.tendency_fixers, 1)

  def test_accumulation_of_diagnosed_evaporation(self):
    # With precipitation constrained, the operator diagnoses evaporation from
    # the water budget, without predicting it.
    operators = _operators(
        water_budget_constraint={'constrain': 'precipitation'}
    )
    surface = operators['era5:surface']['config']
    surface['variables'].remove('mean_evaporation_rate')
    surface['variables'].append('precipitation')
    config = demo_test_utils.model_config(operators=operators)
    self.assertIsNotNone(config.water_budget)

  def test_accumulation_of_operator_without_evaporation_raises(self):
    operators = _operators()
    surface = operators['era5:surface']['config']
    surface['variables'].remove('mean_evaporation_rate')
    del surface['water_budget_constraint']
    with self.assertRaisesRegex(
        ValueError, r"The accumulation reads \['mean_evaporation_rate'\]"
    ):
      demo_test_utils.model_config(operators=operators)

  def test_energy_balance_of_unknown_operator_raises(self):
    overrides = _energy_balance_overrides()
    overrides['tendency_fixers'][0]['config']['operator'] = 'bogus'
    with self.assertRaisesRegex(
        ValueError,
        "Temperature energy balance reads operator 'bogus', which is not",
    ):
      demo_test_utils.model_config(**overrides)

  def test_energy_balance_of_operator_without_fluxes_raises(self):
    overrides = _energy_balance_overrides()
    del overrides['operators']
    with self.assertRaisesRegex(
        ValueError,
        r"Temperature energy balance reads \['surface_latent_heat_flux',"
        r".*from operator 'era5:surface'",
    ):
      demo_test_utils.model_config(**overrides)

  def test_energy_balance_with_ice_needs_ice_tracer(self):
    overrides = _energy_balance_overrides()
    overrides['operators']['era5:surface']['config']['variables'].append(
        'snowfall'
    )
    overrides['tendency_fixers'][0]['config'][
        'use_liquid_ice_moist_static_energy'
    ] = True
    with self.assertRaisesRegex(
        ValueError,
        r"reads tracers \['specific_cloud_ice_water_content'\], which are not",
    ):
      demo_test_utils.model_config(**overrides)

  def test_unknown_tendency_fixer_raises(self):
    with self.assertRaisesRegex(
        ValueError, "Unknown Tendency fixer type 'bogus'"
    ):
      demo_test_utils.model_config(tendency_fixers=[{'type': 'bogus'}])

  def test_repeated_tendency_fixer_raises(self):
    overrides = _energy_balance_overrides()
    overrides['tendency_fixers'] *= 2
    with self.assertRaisesRegex(
        ValueError,
        r"Tendency fixers \['temperature_energy_balance'\] are given more",
    ):
      demo_test_utils.model_config(**overrides)

  def test_energy_balance_with_conserved_temperature_raises(self):
    dycore = demo_test_utils.MODEL_CONFIG['dycore'] | {
        'conserve_global_mean': ['log_surface_pressure', 'temperature']
    }
    with self.assertRaisesRegex(
        ValueError,
        "Tendency fixer 'temperature_energy_balance' adjusts"
        r" \['temperature'\].*use one or the other",
    ):
      demo_test_utils.model_config(dycore=dycore, **_energy_balance_overrides())

  def test_global_energy_from_yaml(self):
    overrides = _global_energy_overrides()
    del overrides['state_fixers']
    config = demo_test_utils.model_config(
        **overrides, **yaml.safe_load(_GLOBAL_ENERGY_YAML)
    )
    self.assertEqual([f.type for f in config.state_fixers], ['global_energy'])

  def test_global_energy_needs_hourly_physics(self):
    timesteps_config = demo_test_utils.MODEL_CONFIG['timesteps'] | {
        'aggregate_every': '1h',
        'physics_timestep': '30 minutes',
    }
    with self.assertRaisesRegex(
        ValueError, 'physics timestep must be 1 hour, got'
    ):
      demo_test_utils.model_config(
          timesteps=timesteps_config, **_global_energy_overrides()
      )

  def test_global_energy_of_operator_without_fluxes_raises(self):
    overrides = _global_energy_overrides()
    del overrides['operators']
    with self.assertRaisesRegex(
        ValueError,
        r"Global energy fixer reads \[.*\] from operator 'era5:surface'",
    ):
      demo_test_utils.model_config(**overrides)

  def test_global_energy_of_unknown_operator_raises(self):
    overrides = _global_energy_overrides(operator='bogus')
    with self.assertRaisesRegex(
        ValueError, "Global energy fixer reads operator 'bogus', which is not"
    ):
      demo_test_utils.model_config(**overrides)

  def test_global_energy_with_conserved_temperature_raises(self):
    dycore = demo_test_utils.MODEL_CONFIG['dycore'] | {
        'conserve_global_mean': ['log_surface_pressure', 'temperature']
    }
    with self.assertRaisesRegex(
        ValueError,
        r"State fixer 'global_energy' adjusts \['temperature'\].*use one or",
    ):
      demo_test_utils.model_config(dycore=dycore, **_global_energy_overrides())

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
