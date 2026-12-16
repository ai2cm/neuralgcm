"""Equivalence tests of `Model` against the reference hybrid model."""

# Tests build models in steps, through private `ModelConfig` methods, to
# assemble reference components or copy reference state into built ones.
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
from neuralgcm.plus import fixers
from neuralgcm.plus import initializers
from neuralgcm.plus import learned_physics
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import networks
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import orography
from neuralgcm.plus import shared_values
from neuralgcm.plus import tendency_diagnostics as tendency_diagnostics_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus.scripts import make_demo_model_data
import pytest
from terrax.atmosphere import diagnostics as atm_diagnostics
from terrax.atmosphere import fixers as atm_fixers
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import module_utils
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import random_processes
from terrax.core import time_integrators
from terrax.core import transforms
from terrax.core import typing
import yaml

_FORCING_KEY = 'ocean'
_CONTEXT_FILTER = typing.SimulationVariable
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


class _LearnedPhysics(nnx.Module):
  """State-dependent learned physics with a random process and a forcing."""

  def __init__(self, ylm_map, dt, sim_units, rngs):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(-1e-6))
    grf_cls = random_processes.VectorizedGaussianRandomField
    self.grf = grf_cls.with_range_of_scales(
        ylm_map=ylm_map,
        dt=dt,
        sim_units=sim_units,
        n_fields=2,
        correlation_time_type=nnx.Param,
        correlation_length_type=nnx.Param,
        rngs=rngs,
    )
    self.forcing = dynamic_io.DynamicInputSlice(
        keys_to_coords={'sea_surface_temperature': ylm_map.lon_lat_grid},
        observation_key=_FORCING_KEY,
    )

  def __call__(self, prognostics):
    noise = self.grf.state_values(self.ylm_map.ylm_grid)
    noise = cx.field(jnp.asarray(noise.data).sum(axis=0), self.ylm_map.ylm_grid)
    sst = self.forcing(prognostics['time'])['sea_surface_temperature']
    tendencies = {
        k: self.scale.get_value() * v
        for k, v in prognostics.items()
        if k != 'time'
    }
    tendencies['log_surface_pressure'] += 1e-7 * noise + 1e-12 * (
        self.ylm_map.to_modal(sst)
    )
    return tendencies


class _Correction(nnx.Module):
  """Assimilation correction with a parameter, a random process and a forcing.

  Corrects temperature and winds by a field built from the column-mean input
  temperature, noise and sea surface temperature.
  """

  def __init__(self, ylm_map, levels, dt, sim_units, rngs):
    self.ylm_map = ylm_map
    self.levels = levels
    self.scale = nnx.Param(jnp.array(1e-2))
    grf_cls = random_processes.VectorizedGaussianRandomField
    self.grf = grf_cls.with_range_of_scales(
        ylm_map=ylm_map,
        dt=dt,
        sim_units=sim_units,
        n_fields=1,
        correlation_time_type=nnx.Param,
        correlation_length_type=nnx.Param,
        rngs=rngs,
    )
    self.forcing = dynamic_io.DynamicInputSlice(
        keys_to_coords={'sea_surface_temperature': ylm_map.lon_lat_grid},
        observation_key=_FORCING_KEY,
    )

  def __call__(self, inputs):
    grid = self.ylm_map.lon_lat_grid
    temperature = jnp.asarray(inputs['temperature'].data)
    column_mean = temperature.mean(axis=tuple(range(temperature.ndim - 2)))
    ylm_grid = self.ylm_map.ylm_grid
    noise = self.grf.state_values(ylm_grid)
    noise = self.ylm_map.to_nodal(
        cx.field(jnp.asarray(noise.data).sum(axis=0), ylm_grid)
    )
    sst = self.forcing(inputs['time'])['sea_surface_temperature']
    base = (
        self.scale.get_value() * (column_mean - column_mean.mean())
        + 1e-3 * noise.data
        + 1e-6 * (jnp.asarray(sst.data) - 280.0)
    )
    volume = cx.coords.compose(self.levels, grid)
    profile = jnp.linspace(0.5, 1.0, self.levels.shape[0])[:, None, None]
    as_volume = lambda c: cx.field(c * profile * base[None], volume)
    return {
        'temperature': as_volume(1.0),
        'u_component_of_wind': as_volume(10.0),
        'v_component_of_wind': as_volume(-10.0),
    }


class _Extract(nnx.Module):

  def __init__(self, key, name):
    self.key = key
    self.name = name

  def __call__(self, inputs, *args, **kwargs):
    return {self.name: inputs[self.key]}


_P_PLUS_E = 'precipitation_plus_evaporation_rate'
_SHARED_GRF = 'observe_grf'
_INTERVAL_KEYS = ('total_precipitation', 'total_evaporation')


class _Surface(transforms.TransformABC):
  """Predicts evaporation constrained by the water budget.

  Evaporation depends on normalized surface pressure and on samples of a
  random process shared with other components.
  """

  def __init__(self, ylm_map, randomness, constraint):
    self.ylm_map = ylm_map
    self.randomness = randomness
    self.constraint = constraint
    self.scale = nnx.Param(jnp.array(3e-5))
    self.norm = transforms.StreamNorm({'lsp': cx.Scalar()})
    # Calibrated statistics, which calls must not change.
    grid = ylm_map.lon_lat_grid
    lat = np.deg2rad(np.asarray(grid.fields['latitude'].data))
    sample = 11.5 + 0.1 * np.cos(lat)[None, :] * np.ones(grid.shape)
    self.norm.stream_norm({'lsp': cx.field(sample, grid)}, update_stats=True)

  def __call__(self, inputs):
    grid = self.ylm_map.lon_lat_grid
    noise = jnp.asarray(self.randomness(inputs)[_SHARED_GRF].data).sum(axis=0)
    lsp = self.ylm_map.to_nodal(inputs['log_surface_pressure'])
    normalized = jnp.asarray(self.norm({'lsp': lsp})['lsp'].data)
    evaporation = -self.scale.get_value() * (1.0 + normalized + noise)
    return self.constraint(
        {'mean_evaporation_rate': cx.field(evaporation, grid)}
    )


def _coupled_components(grids, model_timesteps, sim_units, *, shared, seed=0):
  """Components coupled like the demo's surface and precipitation operators.

  A surface operator reads a random process and a precipitation plus
  evaporation diagnostic, and is also called by a tendency diagnostic, whose
  values a precipitation operator reads.

  Args:
    grids: Model grids.
    model_timesteps: Model timesteps.
    sim_units: Simulation units.
    shared: Whether coupled values are passed as shared values, as `Model`
      requires, or by sharing modules, as the reference model allows.
    seed: Seed of parameters and random processes.

  Returns:
    The components.
  """
  grid = grids.model.lon_lat_grid
  dt = model_timesteps.physics_timestep
  grf = random_processes.VectorizedGaussianRandomField.with_range_of_scales(
      ylm_map=grids.model,
      dt=dt,
      sim_units=sim_units,
      n_fields=2,
      correlation_time_type=nnx.Param,
      correlation_length_type=nnx.Param,
      rngs=nnx.Rngs(seed + 2),
  )
  extract_p_plus_e = atm_diagnostics.ExtractPrecipitationPlusEvaporation(
      ylm_map=grids.model,
      levels=grids.levels,
      moisture_species=test_utils.TRACER_NAMES,
      sim_units=sim_units,
  )
  p_plus_e = diagnostics.InstantDiagnostic(extract_p_plus_e, {_P_PLUS_E: grid})
  constraint_keys = dict(
      var_to_constrain='mean_evaporation_rate',
      precipitation_key='precipitation',
      evaporation_key='mean_evaporation_rate',
  )
  values = shared_values.SharedValues()  # Used only if shared.
  if shared:
    randomness = shared_values.SharedValueFeatures(values, [_SHARED_GRF])
    constraint = shared_values.ConstrainWaterBudget(values, **constraint_keys)
  else:
    randomness = feature_transforms.RandomnessFeatures(
        random_process=grf, coord=grid, feature_name=_SHARED_GRF
    )
    constraint = atm_transforms.ConstrainWaterBudget(
        p_plus_e_diagnostic=p_plus_e, **constraint_keys
    )
  surface = observation_operators.TransformObservationOperator(
      _Surface(grids.model, randomness, constraint)
  )
  precip_and_evap = diagnostics.IntervalDiagnostic(
      atm_diagnostics.ExtractPrecipitationAndEvaporation(
          observation_operator=surface,
          operator_query={'mean_evaporation_rate': grid},
          extract_p_plus_e=extract_p_plus_e,
          dt=dt,
          evaporation_key='mean_evaporation_rate',
          output_precipitation_key='total_precipitation',
          output_evaporation_key='total_evaporation',
          evaporation_scaling='cumulative',
          precipitation_scaling='cumulative',
          sim_units=sim_units,
      ),
      {k: grid for k in _INTERVAL_KEYS},
      interval=np.timedelta64(1, 'h'),
      resolution=np.timedelta64(30, 'm'),
  )
  if shared:
    precip_features = shared_values.SharedValueFeatures(values, _INTERVAL_KEYS)
  else:
    precip_features = feature_transforms.DiagnosticValueFeatures(
        precip_and_evap
    )
  return model_lib._ModelComponents(
      learned_physics=_LearnedPhysics(
          grids.model, dt, sim_units, nnx.Rngs(seed)
      ),
      tendency_fixers=[],
      state_fixers=[],
      tendency_diagnostics={
          'p_plus_e': p_plus_e,
          'precip_and_evap': precip_and_evap,
      },
      operators={
          'surface': surface,
          'precip': observation_operators.TransformObservationOperator(
              precip_features
          ),
      },
      shared_randomness=(
          {_SHARED_GRF: shared_values.SharedRandomProcess(grf, grid)}
          if shared
          else {}
      ),
  )


def _components(
    grids,
    model_timesteps,
    sim_units,
    seed=0,
    with_correction=False,
    correction_timedelta=None,
    correction_cls=None,
):
  ylm_grid = grids.model.ylm_grid
  corrections: dict[str, initializers.AssimilationCorrection] = {}
  if with_correction:
    corrections[_SOURCE] = initializers.AssimilationCorrection(
        (correction_cls or _Correction)(
            grids.model,
            grids.levels,
            model_timesteps.physics_timestep,
            sim_units,
            nnx.Rngs(seed + 1),
        ),
        _timedelta_coord(correction_timedelta),
    )
  return model_lib._ModelComponents(
      learned_physics=_LearnedPhysics(
          grids.model,
          model_timesteps.physics_timestep,
          sim_units,
          nnx.Rngs(seed),
      ),
      tendency_fixers=[],
      state_fixers=[],
      tendency_diagnostics={
          'instant': diagnostics.InstantDiagnostic(
              _Extract('log_surface_pressure', 'lsp_tendency'),
              {'lsp_tendency': ylm_grid},
          ),
          'interval': diagnostics.IntervalDiagnostic(
              _Extract('temperature', 'temperature_tendency'),
              {
                  'temperature_tendency': cx.coords.compose(
                      grids.levels, ylm_grid
                  )
              },
              interval=np.timedelta64(2, 'h'),
              resolution=np.timedelta64(1, 'h'),
          ),
      },
      assimilation_corrections=corrections,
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
  return config._assemble(
      parts, components(parts.grids, parts.timesteps, parts.sim_units)
  )


def _build(
    separate_dycore,
    remat: model_lib.Remat = 'none',
    source=None,
    with_correction=None,
    correction_cls=None,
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
          correction_cls=correction_cls,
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
    components: Components of the reference, by default those of `_build`.
    step_start_diagnostics: Diagnostics of the reference's prognostics at
      the start of every physics step, by name.
    tendency_fixers: Tendency fixers of the reference.
    state_fixers: State fixers of the reference.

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
    components = _components(
        grids,
        model_timesteps,
        test_utils.SIM_UNITS,
        with_correction=source is not None,
        correction_timedelta=(
            None if source is None else source.correction_timedelta
        ),
    )
  sources = {}
  if source is not None:
    sources[_SOURCE] = hybrid_atmosphere.AssimilationSource(
        levels=coordinates.PressureLevels(source.pressure_levels),
        # Typed as a Transform, but takes any module mapping inputs to outputs.
        correction=components.assimilation_corrections[_SOURCE].module,  # pyrefly: ignore[bad-argument-type]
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
          'sea_surface_temperature': cx.field(
              sst, cx.coords.compose(timedelta, grid)
          ),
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


def _trees_equal(actual, expected):
  equal = jax.tree.map(
      lambda a, b: bool((_unwrap_keys(a) == _unwrap_keys(b)).all()),
      actual,
      expected,
  )
  return all(jax.tree.leaves(equal))


def _assert_fields_equal(test, actual, expected):
  test.assertEqual(set(actual), set(expected))
  for k in expected:
    test.assertEqual(actual[k].coordinate, expected[k].coordinate, msg=k)
    np.testing.assert_array_equal(actual[k].data, expected[k].data, err_msg=k)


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
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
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
        'nondim_diagnostics': {'lsp_tendency': grids.model.ylm_grid},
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
        _assert_fields_equal(
            self,
            model.physics_step.diagnostic_values(state.context.physics_step),
            reference.diagnostic_values(),
        )
        actual_obs = model.observe(state, queries, forcings)
        expected_obs = reference.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual_obs[k], expected_obs[k])

  def test_interval_diagnostic_accumulates(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    state = model.step(state, _forcings(grids))
    values = model.physics_step.diagnostic_values(state.context.physics_step)
    self.assertGreater(
        np.abs(np.asarray(values['temperature_tendency'].data)).max(), 0
    )

  def test_gradient_matches_reference_model(self):
    model = _build(separate_dycore=False)
    reference = _reference_model(model)
    grids = test_utils.small_grids(False)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(0))
    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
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
    scale_grad = grads['physics_step']['learned_physics']['module']['scale']
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)
    np.testing.assert_array_equal(
        scale_grad.get_value(),
        reference_grads['learned_physics']['scale'].get_value(),
    )
    # Gradients do not mutate the model, whose context is explicit.
    np.testing.assert_array_equal(
        # NnxAdapter.module is typed nnx.Module; here it is _LearnedPhysics.
        model.physics_step.learned_physics.module.scale.get_value(),  # pyrefly: ignore[missing-attribute]
        np.float32(-1e-6),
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

  def test_ambiguous_initial_inputs_raise(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    inputs = _inputs(grids)
    inputs['atmosphere_prognostics'] = inputs['nondim_atmosphere_prognostics']
    with self.assertRaisesRegex(ValueError, 'exactly one'):
      model.initial_state(inputs, _forcings(grids), cx.field(jax.random.key(0)))

  def test_shared_state_raises(self):
    grids = test_utils.small_grids(False)
    shared = diagnostics.InstantDiagnostic(
        _Extract('log_surface_pressure', 'lsp_tendency'),
        {'lsp_tendency': grids.model.ylm_grid},
    )

    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.tendency_diagnostics = {'a': shared, 'b': shared}
      return built

    with self.assertRaisesRegex(ValueError, 'shares mutable state'):
      _assemble(_config(separate_dycore=False), components)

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
    grids = test_utils.small_grids(False)

    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.operators = {
          key: operator_utils.primitive_equations_state_operator(grids.model)
      }
      return built

    with self.assertRaisesRegex(ValueError, repr(key)):
      _assemble(_config(separate_dycore=False), components)

  def test_adapter_does_not_mutate_module(self):
    grids = test_utils.small_grids(False)
    built = _components(
        grids, _config(False).timesteps.build(), test_utils.SIM_UNITS
    )
    adapter = nnx_adapter.NnxAdapter(built.learned_physics)
    before = nnx.as_pure(nnx.state(built.learned_physics, _CONTEXT_FILTER))
    context = adapter.init_context(cx.field(jax.random.key(1)))
    context = adapter.advance(context)
    after = nnx.as_pure(nnx.state(built.learned_physics, _CONTEXT_FILTER))
    _assert_trees_equal(before, after)
    self.assertFalse(_trees_equal(before, context))


_DRY_AIR_MASS = 'global_dry_air_mass'
_DRY_AIR_MASS_FIXER = fixers.StateFixerSelector(_DRY_AIR_MASS)


class _MassSource(nnx.Module):
  """Learned physics raising surface pressure 1% and humidity 10% per 2h."""

  def __init__(self, ylm_map, sim_units):
    self.ylm_map = ylm_map
    self.rate = 1 / sim_units.nondimensionalize_timedelta64(
        np.timedelta64(2, 'h')
    )

  def __call__(self, prognostics):
    tendencies = {k: 0 * v for k, v in prognostics.items() if k != 'time'}
    lon_lat_grid = self.ylm_map.lon_lat_grid
    tendencies['log_surface_pressure'] = self.ylm_map.to_modal(
        cx.field(jnp.full(lon_lat_grid.shape, 0.01 * self.rate), lon_lat_grid)
    )
    tendencies['specific_humidity'] = (
        0.1 * self.rate * prognostics['specific_humidity']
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
  parts = config._build_parts(
      parallelism.Mesh(),
      test_utils.model_data(
          test_utils.small_grids(separate_dycore).model.lon_lat_grid
      ),
      nnx.Rngs(0),
  )
  components = _components(parts.grids, parts.timesteps, parts.sim_units)
  components.state_fixers = [
      f.build(parts.feature_parts, components.operators) for f in state_fixers
  ]
  if learned_physics is not None:
    components.learned_physics = learned_physics(parts.grids, parts.sim_units)
  return config._assemble(parts, components)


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
    start_diagnostic_keys = {'column_dry_air_mass'}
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
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )
        expected_values = {
            k: v
            for k, v in reference.diagnostic_values().items()
            if k not in start_diagnostic_keys
        }
        _assert_fields_equal(
            self,
            model.physics_step.diagnostic_values(state.context.physics_step),
            expected_values,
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
    # The fixer restores dry air mass at each of the 4 physics steps. A
    # float32 rounding (relative 1.2e-7) of log surface pressure, about 11.5
    # in Pa, changes mass by about 1.4e-6 relative, and the fixer and this
    # measurement each round it a few times per step. 3e-5 allows about 20
    # such roundings, and is ten times below the change of the humidity
    # alone, 3e-4, which a fixer ignoring humidity would leave.
    self.assertLess(abs(mass_change([_DRY_AIR_MASS_FIXER])), 3e-5)


_FLUXES = 'fluxes'
_ENERGY = 'energy'
_ENERGY_RESIDUALS = tendency_diagnostics_lib.TendencyDiagnosticSelector(
    'energy_residuals', {'operator': _FLUXES}
)
_ENERGY_BALANCE = fixers.TendencyFixerSelector(
    'temperature_energy_balance', {'diagnostic': _ENERGY}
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
  return observation_operators.TransformObservationOperator(
      _Fluxes(grids.model, sim_units, watts or _FLUX_WATTS, scale)
  )


def _build_with_energy_balance(model_config, components, tendency_fixers):
  """Builds `model_config` with an `energy_residuals` diagnostic `_ENERGY`.

  Args:
    model_config: Config of the model, without operators or diagnostics.
    components: Builds the components of the model from grids, timesteps and
      sim units.
    tendency_fixers: Selectors of the tendency fixers of the model.

  Returns:
    The model.
  """
  parts = model_config._build_parts(
      parallelism.Mesh(),
      test_utils.model_data(test_utils.small_grids(False).model.lon_lat_grid),
      nnx.Rngs(0),
  )
  built = components(parts.grids, parts.timesteps, parts.sim_units)
  built.operators[_FLUXES] = _flux_operator(parts.grids, parts.sim_units)
  built.tendency_diagnostics[_ENERGY] = _ENERGY_RESIDUALS.build(
      parts.feature_parts, built.operators
  )
  built.tendency_fixers = [
      f.build(parts.feature_parts) for f in tendency_fixers
  ]
  return model_config._assemble(parts, built)


class _UniformHeating(nnx.Module):
  """Learned physics heating every level at a fixed nondimensional rate."""

  def __init__(self, ylm_map, levels, rate):
    self.ylm_map = ylm_map
    self.levels = levels
    self.rate = rate

  def __call__(self, prognostics):
    tendencies = {k: 0 * v for k, v in prognostics.items() if k != 'time'}
    volume = cx.coords.compose(self.levels, self.ylm_map.lon_lat_grid)
    heating = cx.field(jnp.full(volume.shape, self.rate), volume)
    tendencies['temperature'] += self.ylm_map.to_modal(heating)
    return tendencies


def _heating_components(rate):
  """Components with learned physics heating uniformly at `rate`."""

  def components(grids, model_timesteps, sim_units):
    del model_timesteps, sim_units  # unused
    return model_lib._ModelComponents(
        learned_physics=_UniformHeating(grids.model, grids.levels, rate),
        tendency_fixers=[],
        state_fixers=[],
    )

  return components


class TendencyFixerTest(absltest.TestCase):

  def test_energy_balance_matches_reference_model(self):
    model = _build_with_energy_balance(
        _config(False), _components, [_ENERGY_BALANCE]
    )
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS
    # The reference is built from terrax modules directly, with the same
    # parameters and orography.
    components = _components(grids, model.timesteps, sim_units)
    flux_operator = _flux_operator(grids, sim_units)
    components.operators[_FLUXES] = flux_operator
    orographies = orography.OrographyConfig().build(
        grids,
        test_utils.model_data(grids.model.lon_lat_grid),
        sim_units,
        nnx.Rngs(0),
    )
    grid = grids.model.lon_lat_grid
    components.tendency_diagnostics[_ENERGY] = diagnostics.InstantDiagnostic(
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
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )
        _assert_fields_equal(
            self,
            model.physics_step.diagnostic_values(state.context.physics_step),
            reference.diagnostic_values(),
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
      parts = config._build_parts(
          parallelism.Mesh(),
          test_utils.model_data(grids.model.lon_lat_grid),
          nnx.Rngs(0),
      )
      components = _heating_components(heating_rate)(
          parts.grids, parts.timesteps, parts.sim_units
      )
      components.operators[_FLUXES] = _flux_operator(
          parts.grids, parts.sim_units, watts, scale=0.0
      )
      components.tendency_diagnostics[_ENERGY] = _ENERGY_RESIDUALS.build(
          parts.feature_parts, components.operators
      )
      components.tendency_fixers = [
          f.build(parts.feature_parts) for f in tendency_fixers
      ]
      model = config._assemble(parts, components)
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
    components: Builds the components of the model from grids, timesteps and
      sim units.

  Returns:
    The model and its parts.
  """
  config = _hourly_physics_config()
  parts = config._build_parts(
      parallelism.Mesh(),
      test_utils.model_data(test_utils.small_grids(False).model.lon_lat_grid),
      nnx.Rngs(0),
  )
  built = components(parts.grids, parts.timesteps, parts.sim_units)
  built.operators[_FLUXES] = _flux_operator(
      parts.grids, parts.sim_units, watts, flux_scale
  )
  built.state_fixers = [
      f.build(parts.feature_parts, built.operators) for f in state_fixers
  ]
  return config._assemble(parts, built), parts


def _global_energy(prognostics, parts):
  """Global integral of the column energy of nondimensional `prognostics`.

  Column energy is p_s Φ_s / g + (p_s / g) Σ_k Δσ_k (Cp T + Lv q + k), with
  surface geopotential Φ_s and kinetic energy per unit mass k. A float64
  reference written from this formula, for sigma levels and without cloud
  ice.

  Args:
    prognostics: Prognostics on sigma levels.
    parts: Parts of the model, for its grids, sim units and orography.

  Returns:
    The global integral, in float64.
  """
  grids, sim_units = parts.grids, parts.sim_units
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
      parts.feature_parts.orography.model.nodal_orography.data, np.float64
  )
  column = (
      surface_pressure * surface_geopotential
      + surface_pressure * np.einsum('k,kxy->xy', thickness, integrand)
  ) / g
  grid = grids.model.lon_lat_grid
  return float(grid.integrate(cx.field(column, grid), radius=1.0).data)


class _RandomStart(nnx.Module):
  """A step start diagnostic with a random process."""

  def __init__(self, ylm_map, dt, sim_units):
    self.grf = (
        random_processes.VectorizedGaussianRandomField.with_range_of_scales(
            ylm_map=ylm_map,
            dt=dt,
            sim_units=sim_units,
            n_fields=1,
            rngs=nnx.Rngs(0),
        )
    )

  def __call__(self, inputs):
    return {}


class GlobalEnergyFixerTest(absltest.TestCase):

  def test_matches_reference_model(self):
    model, parts = _build_with_global_energy([_GLOBAL_ENERGY])
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS
    # The reference reads the budget at the start of a step from a step start
    # diagnostic, which plus computes within the fixer. Its modules are built
    # from terrax directly, with the same parameters and orography.
    components = _components(grids, model.timesteps, sim_units)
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
    budget_keys = {'column_energy', 'column_energy_budget'}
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
                {k: grid for k in budget_keys},
            )
        },
        state_fixers=[atm_fixers.GlobalEnergyFixer(*args)],
    )
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
    reference.update_dynamic_inputs(forcings)
    for step in range(3):
      with self.subTest(step=step):
        state = model.step(state, forcings)
        reference.advance()
        _assert_fields_equal(
            self, state.prognostics, reference.prognostics.get_value()
        )
        expected_values = {
            k: v
            for k, v in reference.diagnostic_values().items()
            if k not in budget_keys
        }
        _assert_fields_equal(
            self,
            model.physics_step.diagnostic_values(state.context.physics_step),
            expected_values,
        )

  def test_global_energy_follows_budget(self):
    grids = test_utils.small_grids(False)
    sim_units = test_utils.SIM_UNITS

    def budget_miss(state_fixers):
      """Relative miss of the global energy budget over one model step."""
      # Learned physics without tendencies leaves the dynamical core, which
      # conserves energy closely, as the only other change of energy.
      model, parts = _build_with_global_energy(
          state_fixers,
          _STRONG_FLUX_WATTS,
          flux_scale=0.0,
          components=_heating_components(0.0),
      )
      state = _initial_state(model, grids)
      start = _global_energy(state.prognostics, parts)
      state = model.step(state, _forcings(grids))
      end = _global_energy(state.prognostics, parts)
      # A step of 2 hours is 2 physics steps, over which the budget adds the
      # net flux into every column for 2 hours.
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
    # grid, at each of 2 physics steps. 1e-5 allows about 80 such roundings,
    # and is 150 times below the flux, which a fixer ignoring it would miss.
    self.assertLess(abs(budget_miss([_GLOBAL_ENERGY])), 1e-5)

  def test_random_start_diagnostic_raises(self):
    grids = test_utils.small_grids(False)
    with self.assertRaisesRegex(ValueError, 'has random processes'):
      fixers.StateFixer(
          diagnose_start=_RandomStart(
              grids.model, np.timedelta64(1, 'h'), test_utils.SIM_UNITS
          ),
          fixer=atm_fixers.GlobalEnergyFixer(
              grids.model,
              grids.levels,
              test_utils.SIM_UNITS,
              orography.OrographyConfig()
              .build(
                  grids,
                  test_utils.model_data(grids.model.lon_lat_grid),
                  test_utils.SIM_UNITS,
                  nnx.Rngs(0),
              )
              .model,
          ),
      )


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
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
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
    grad = source_grads['correction']['module']['scale']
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

  def test_correction_sharing_state_with_physics_raises(self):

    def components(grids, model_timesteps, sim_units):
      built = _components(
          grids, model_timesteps, sim_units, with_correction=True
      )
      correction = built.assimilation_corrections[_SOURCE].module
      # Both are typed nnx.Module; here they are _Correction and _LearnedPhysics.
      correction.grf = built.learned_physics.grf  # pyrefly: ignore[missing-attribute]
      return built

    with self.assertRaisesRegex(ValueError, 'shares mutable state'):
      _assemble(_config(False, source=_source()), components)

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

    class Correction(_Correction):

      def __call__(self, inputs):
        outputs = super().__call__(inputs)
        if drop is not None:
          del outputs[drop]
        if extra is not None:
          outputs[extra] = outputs['temperature']
        return outputs

    source = _source()
    model = _build(False, source=source, correction_cls=Correction)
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
      _assemble(config, functools.partial(_components, with_correction=False))

  def test_nondim_data_key_raises(self):
    with self.assertRaisesRegex(ValueError, 'physical units'):
      initializers.AssimilationSourceConfig(data_key='nondim_era5')

  def test_empty_pressure_levels_raises(self):
    with self.assertRaisesRegex(ValueError, 'must not be empty'):
      initializers.AssimilationSourceConfig(pressure_levels=[])


def _build_coupled(remat: model_lib.Remat = 'none', components=None):
  if components is None:
    components = functools.partial(_coupled_components, shared=True)
  return _assemble(_config(separate_dycore=False, remat=remat), components)


def _coupled_queries(grids) -> typing.Queries:
  grid = grids.model.lon_lat_grid
  return {
      'nondim_surface': {'mean_evaporation_rate': grid, 'precipitation': grid},
      'nondim_precip': {k: grid for k in _INTERVAL_KEYS},
  }


class CoupledTest(parameterized.TestCase):
  """Tests of components coupled through shared values."""

  @parameterized.named_parameters(
      dict(testcase_name='no_remat', remat='none'),
      dict(testcase_name='remat_timestep', remat='timestep'),
  )
  def test_matches_reference_model(self, remat):
    model = _build_coupled(remat)
    grids = test_utils.small_grids(False)
    components = _coupled_components(
        grids, model.timesteps, test_utils.SIM_UNITS, shared=False
    )
    reference = _reference_model(model, remat, components=components)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
    # Typed as the operator protocol; here it is a TransformObservationOperator.
    grf = components.operators['surface'].transform.randomness.random_process  # pyrefly: ignore[missing-attribute]
    [grf_rng] = cx.cmap(lambda k: tuple(jax.random.split(k, 1)))(
        demo_test_utils.model_rngs(rng).shared
    )
    demo_test_utils.sample_random_processes(grf, grf_rng)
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
            model.physics_step.diagnostic_values(state.context.physics_step),
            reference.diagnostic_values(),
        )
        actual_obs = model.observe(state, queries, forcings)
        expected_obs = reference.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual_obs[k], expected_obs[k])

  def test_constraint_binds(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = model.step(_initial_state(model, grids), forcings)
    surface = model.observe(state, _coupled_queries(grids), forcings)[
        'nondim_surface'
    ]
    p_plus_e = np.asarray(
        model.physics_step.diagnostic_values(state.context.physics_step)[
            _P_PLUS_E
        ].data
    )
    evaporation = np.asarray(surface['mean_evaporation_rate'].data)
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

  def test_gradient_reaches_shared_operator(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    queries = {'nondim_precip': {'total_evaporation': grids.model.lon_lat_grid}}

    def loss(model):
      observed = model.observe(model.step(state, forcings), queries, forcings)
      return (observed['nondim_precip']['total_evaporation'].data ** 2).sum()

    # The precipitation operator depends on the surface operator's parameter
    # only through the tendency diagnostic calling the same operator, whose
    # parameter is listed once, under the first path to it.
    diagnostic = model.physics_step.tendency_diagnostics['precip_and_evap']
    # NnxAdapter.module is typed nnx.Module; these are the test's modules.
    surface = model.operators['surface'].module.transform  # pyrefly: ignore[missing-attribute]
    self.assertIs(
        diagnostic.module.extract.observation_operator.transform,  # pyrefly: ignore[missing-attribute]
        surface,
    )
    grads = nnx.grad(loss)(model)
    scale_grad = grads['operators']['surface']['module']['transform']['scale']
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)

  def test_reserved_forcings_key_raises(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    forcings = shared_values.with_shared_values(_forcings(grids), {})
    with self.assertRaisesRegex(ValueError, 'reserved for shared values'):
      model.step(state, forcings)

  def test_process_shared_twice_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _coupled_components(
          grids, model_timesteps, sim_units, shared=True
      )
      [process] = built.shared_randomness.values()
      built.shared_randomness[_P_PLUS_E] = shared_values.SharedRandomProcess(
          # NnxAdapter.module is typed nnx.Module; here it is a random process.
          process.process.module,  # pyrefly: ignore[bad-argument-type]
          grids.model.lon_lat_grid,
      )
      return built

    with self.assertRaisesRegex(ValueError, 'shares mutable state'):
      _build_coupled(components=components)

  def test_shared_value_name_collision_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _coupled_components(
          grids, model_timesteps, sim_units, shared=True
      )
      built.shared_randomness = {
          _P_PLUS_E: built.shared_randomness[_SHARED_GRF]
      }
      return built

    with self.assertRaisesRegex(ValueError, 'already shared'):
      _build_coupled(components=components)

  def test_reading_later_diagnostic_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _coupled_components(
          grids, model_timesteps, sim_units, shared=True
      )
      # The surface operator in `precip_and_evap` reads the value of
      # `p_plus_e`, which is not yet updated if called first.
      built.tendency_diagnostics = dict(
          reversed(built.tendency_diagnostics.items())
      )
      return built

    with self.assertRaisesRegex(
        ValueError, f"Tendency diagnostic 'precip_and_evap' reads.*{_P_PLUS_E}"
    ):
      _build_coupled(components=components)

  def test_reading_unknown_shared_value_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _coupled_components(
          grids, model_timesteps, sim_units, shared=True
      )
      [features] = module_utils.retrieve_subclass_modules(
          built.operators['precip'], shared_values.SharedValueFeatures
      )
      features.keys = ('unknown',)
      return built

    with self.assertRaisesRegex(ValueError, "Operator 'precip' reads"):
      _build_coupled(components=components)

  def test_shared_operator_requires_model(self):
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    surface = model.operators['surface'].module
    inputs = _inputs(grids)['nondim_atmosphere_prognostics']
    query = {'mean_evaporation_rate': grids.model.lon_lat_grid}
    with self.assertRaisesRegex(ValueError, 'only set when called by a model'):
      adapter = nnx_adapter.NnxAdapter(surface)
      adapter.apply(
          adapter.init_context(None),
          _forcings(grids),
          lambda m: m.observe(inputs, query),
      )


_DYCORE_WITHOUT_CONSERVATION = demo_test_utils.MODEL_CONFIG['dycore'] | {
    'conserve_global_mean': []
}


_ENERGY_BALANCE_YAML = """
tendency_fixers:
  - type: temperature_energy_balance
    config: {diagnostic: energy}
"""


def _energy_balance_overrides():
  """Demo config overrides adding an energy balance fixer.

  The demo's surface operator also predicts the energy fluxes, which an
  `energy_residuals` diagnostic `energy` reads.
  """
  model = copy.deepcopy(demo_test_utils.MODEL_CONFIG)
  variables = model['operators']['era5:surface']['config']['variables']
  variables.extend(
      k
      for k in tendency_diagnostics_lib.energy_flux_names(False, False)
      if k not in variables
  )
  model['tendency_diagnostics']['energy'] = {
      'type': 'energy_residuals',
      'config': {'operator': 'era5:surface'},
  }
  return {
      'operators': model['operators'],
      'tendency_diagnostics': model['tendency_diagnostics'],
      'tendency_fixers': [{
          'type': 'temperature_energy_balance',
          'config': {'diagnostic': 'energy'},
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
  del overrides['tendency_diagnostics']
  overrides['state_fixers'] = [
      {'type': 'global_energy', 'config': {'operator': operator}}
  ]
  return overrides


class ModelConfigTest(absltest.TestCase):

  def test_diagnostic_observed_as_operator_key_raises(self):
    diagnostics_config = copy.deepcopy(
        demo_test_utils.MODEL_CONFIG['tendency_diagnostics']
    )
    diagnostics_config['precip_and_evap']['observed_as'] = 'era5:surface'
    with self.assertRaisesRegex(ValueError, r"\['era5:surface'\] are used"):
      demo_test_utils.model_config(tendency_diagnostics=diagnostics_config)

  def test_reserved_operator_key_raises_at_config(self):
    for key in ('diagnostics', 'nondim_precip'):
      with self.subTest(key):
        diagnostics_config = copy.deepcopy(
            demo_test_utils.MODEL_CONFIG['tendency_diagnostics']
        )
        diagnostics_config['precip_and_evap']['observed_as'] = key
        with self.assertRaisesRegex(ValueError, 'must not start with'):
          demo_test_utils.model_config(tendency_diagnostics=diagnostics_config)

  def test_operator_at_prognostics_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['era5:pressure'\] are used"):
      demo_test_utils.model_config(prognostics_data_key='era5:pressure')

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
        config.tendency_diagnostics['energy'].type, 'energy_residuals'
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
      scales[name] = table.assign({
          k: flux
          for k in tendency_diagnostics_lib.energy_flux_names(False, False)
      })
    data = dataclasses.replace(data, scales=scales)
    parts = config._build_parts(parallelism.Mesh(), data, nnx.Rngs(0))
    model = config._assemble(parts, config._build_components(parts))
    self.assertLen(model.physics_step.tendency_fixers, 1)
    self.assertIn('energy', model.physics_step.tendency_diagnostics)

  def test_two_energy_residuals_raise(self):
    overrides = _energy_balance_overrides()
    diagnostics_config = overrides['tendency_diagnostics']
    diagnostics_config['energy2'] = diagnostics_config['energy']
    with self.assertRaisesRegex(
        ValueError, "at most one 'energy_residuals' tendency diagnostic"
    ):
      demo_test_utils.model_config(**overrides)

  def test_precipitation_and_evaporation_of_diagnosed_evaporation(self):
    # With precipitation constrained, the operator diagnoses evaporation from
    # the water budget, without predicting it.
    operators = copy.deepcopy(demo_test_utils.MODEL_CONFIG['operators'])
    surface = operators['era5:surface']['config']
    surface['variables'].remove('mean_evaporation_rate')
    surface['variables'].append('precipitation')
    surface['water_budget'] = {'constrain': 'precipitation'}
    config = demo_test_utils.model_config(operators=operators)
    self.assertIn('precip_and_evap', config.tendency_diagnostics)

  def test_energy_residuals_of_unknown_operator_raises(self):
    overrides = _energy_balance_overrides()
    overrides['tendency_diagnostics']['energy']['config']['operator'] = 'bogus'
    with self.assertRaisesRegex(
        ValueError, "Energy residuals reads operator 'bogus', which is not"
    ):
      demo_test_utils.model_config(**overrides)

  def test_energy_residuals_of_operator_without_fluxes_raises(self):
    overrides = _energy_balance_overrides()
    del overrides['operators']
    with self.assertRaisesRegex(
        ValueError,
        r"Energy residuals reads \['surface_latent_heat_flux',"
        r".*from operator 'era5:surface'",
    ):
      demo_test_utils.model_config(**overrides)

  def test_energy_residuals_with_ice_needs_ice_tracer(self):
    overrides = _energy_balance_overrides()
    overrides['operators']['era5:surface']['config']['variables'].append(
        'snowfall'
    )
    overrides['tendency_diagnostics']['energy']['config'][
        'use_liquid_ice_moist_static_energy'
    ] = True
    with self.assertRaisesRegex(
        ValueError,
        r"reads tracers \['specific_cloud_ice_water_content'\], which are not",
    ):
      demo_test_utils.model_config(**overrides)

  def test_precipitation_and_evaporation_of_operator_without_it_raises(self):
    operators = copy.deepcopy(demo_test_utils.MODEL_CONFIG['operators'])
    operators['era5:surface']['config']['variables'].remove(
        'mean_evaporation_rate'
    )
    del operators['era5:surface']['config']['water_budget']
    with self.assertRaisesRegex(
        ValueError,
        r"Precipitation and evaporation reads \['mean_evaporation_rate'\]",
    ):
      demo_test_utils.model_config(operators=operators)

  def test_energy_balance_of_other_diagnostic_raises(self):
    for diagnostic in ('p_plus_e', 'bogus'):
      with self.subTest(diagnostic):
        overrides = _energy_balance_overrides()
        overrides['tendency_fixers'][0]['config']['diagnostic'] = diagnostic
        with self.assertRaisesRegex(
            ValueError,
            f"reads tendency diagnostic '{diagnostic}', which must be of type"
            " 'energy_residuals'",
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

  def test_build_leaves_no_shared_values(self):
    config = demo_test_utils.model_config()
    parts = config._build_parts(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    config._build_components(parts)
    self.assertEqual(parts.feature_parts.shared_values.values.get_value(), {})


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
