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
from neuralgcm.plus import initializers
from neuralgcm.plus import learned_physics
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import networks
from neuralgcm.plus import orography
from neuralgcm.plus import simulation_state
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus.scripts import make_demo_model_data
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


def _coupled_components(grids, model_timesteps, sim_units, seed=0):
  """Components coupled like the demo's surface and precipitation operators.

  A surface operator reads a random process and a precipitation plus
  evaporation diagnostic, and is also called by a tendency diagnostic, whose
  values a precipitation operator reads. Each reader holds the module it
  reads.

  Args:
    grids: Model grids.
    model_timesteps: Model timesteps.
    sim_units: Simulation units.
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
  precip_features = feature_transforms.DiagnosticValueFeatures(precip_and_evap)
  return model_lib._ModelComponents(
      learned_physics=_LearnedPhysics(
          grids.model, dt, sim_units, nnx.Rngs(seed)
      ),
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
      shared_randomness={_SHARED_GRF: grf},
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
    model, remat: model_lib.Remat = 'none', source=None, components=None
):
  """The reference model with the same components and settings as `model`.

  Args:
    model: Model whose settings to use.
    remat: Remat setting of `model`, mapped to the reference's remat flags.
    source: Assimilation source of `model`, if any.
    components: Components of the reference, by default those of `_build`.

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
            model.diagnostic_values(state),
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
    values = model.diagnostic_values(state)
    self.assertGreater(
        np.abs(np.asarray(values['temperature_tendency'].data)).max(), 0
    )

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
    scale_grad = grads['physics_step']['learned_physics']['scale']
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)
    np.testing.assert_array_equal(
        scale_grad.get_value(),
        reference_grads['learned_physics']['scale'].get_value(),
    )
    # Gradients do not mutate the model, whose context is explicit.
    np.testing.assert_array_equal(
        # Typed nnx.Module; here it is _LearnedPhysics.
        model.physics_step.learned_physics.scale.get_value(),  # pyrefly: ignore[missing-attribute]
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

  def test_diagnostics_with_the_same_value_name_raise(self):
    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.tendency_diagnostics['other'] = diagnostics.InstantDiagnostic(
          _Extract('temperature', 'lsp_tendency'),
          {'lsp_tendency': grids.model.ylm_grid},
      )
      return built

    with self.assertRaisesRegex(ValueError, "'instant' and 'other' both have"):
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

  def test_calls_do_not_mutate_model(self):
    model = _build(separate_dycore=False)
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    before = nnx.as_pure(nnx.state(model))
    state = _initial_state(model, grids)
    advanced = model.step(state, forcings)
    model.observe(
        advanced,
        {'nondim_diagnostics': {'lsp_tendency': grids.model.ylm_grid}},
        forcings,
    )
    _assert_trees_equal(nnx.as_pure(nnx.state(model)), before)
    # The state the model would have mutated is carried in the context.
    self.assertFalse(_trees_equal(state.context, advanced.context))
    self.assertFalse(
        _trees_equal(state.context, simulation_state.simulation_state(model))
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

  def test_step_keeps_initializer_state(self):
    # No step reads the random fields of a correction, so none advances them.
    source = _source()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    model = _build(False, source=source)
    state = model.initial_state(
        _source_inputs(grids, source), forcings, cx.field(jax.random.key(0))
    )
    before = jax.tree.leaves(state.context['initializer'])
    after = jax.tree.leaves(model.step(state, forcings).context['initializer'])
    self.assertNotEmpty(before)
    for a, b in zip(after, before, strict=True):
      if jnp.issubdtype(b.dtype, jax.dtypes.prng_key):
        a, b = jax.random.key_data(a), jax.random.key_data(b)
      np.testing.assert_array_equal(a, b)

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
    components = _coupled_components
  return _assemble(_config(separate_dycore=False, remat=remat), components)


def _coupled_queries(grids) -> typing.Queries:
  grid = grids.model.lon_lat_grid
  return {
      'nondim_surface': {'mean_evaporation_rate': grid, 'precipitation': grid},
      'nondim_precip': {k: grid for k in _INTERVAL_KEYS},
  }


class CoupledTest(parameterized.TestCase):
  """Tests of components coupled by holding the same modules."""

  @parameterized.named_parameters(
      dict(testcase_name='no_remat', remat='none'),
      dict(testcase_name='remat_timestep', remat='timestep'),
  )
  def test_matches_reference_model(self, remat):
    model = _build_coupled(remat)
    grids = test_utils.small_grids(False)
    components = _coupled_components(
        grids, model.timesteps, test_utils.SIM_UNITS
    )
    reference = _reference_model(model, remat, components=components)
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))

    state = model.initial_state(inputs, forcings, rng)
    demo_test_utils.sample_random_processes(
        reference.learned_physics, demo_test_utils.model_rngs(rng).physics
    )
    grf = components.shared_randomness[_SHARED_GRF]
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
            model.diagnostic_values(state),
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
    p_plus_e = np.asarray(model.diagnostic_values(state)[_P_PLUS_E].data)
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
    # Typed by their interfaces; these are the test's modules.
    surface = model.operators['surface'].transform  # pyrefly: ignore[missing-attribute]
    self.assertIs(
        diagnostic.extract.observation_operator.transform,  # pyrefly: ignore[missing-attribute]
        surface,
    )
    grads = nnx.grad(loss)(model)
    [scale_grad] = [
        variable
        for path, variable in nnx.to_flat_state(grads)
        if path[-2:] == ('transform', 'scale')
    ]
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)

  def test_readers_hold_the_shared_process(self):
    # Readers hold the shared process itself, whose sample is carried in the
    # context and advances with a step.
    model = _build_coupled()
    grids = test_utils.small_grids(False)
    forcings = _forcings(grids)
    state = _initial_state(model, grids)
    bound = simulation_state.bind(model, state.context)
    first = bound.shared_randomness[_SHARED_GRF]
    reader = bound.operators['surface'].transform.randomness.random_process  # pyrefly: ignore[missing-attribute]
    self.assertIs(reader, first)
    advanced = model.step(state, forcings)
    rebound = simulation_state.bind(model, advanced.context)
    grid = grids.model.ylm_grid
    self.assertFalse(
        np.array_equal(
            first.state_values(grid).data,
            rebound.shared_randomness[_SHARED_GRF].state_values(grid).data,
        )
    )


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

  def test_diagnostic_reading_unknown_operator_raises(self):
    diagnostics_config = copy.deepcopy(
        demo_test_utils.MODEL_CONFIG['tendency_diagnostics']
    )
    diagnostics_config['precip_and_evap']['config']['operator'] = 'unknown'
    with self.assertRaisesRegex(ValueError, r"reads operators \['unknown'\]"):
      demo_test_utils.model_config(tendency_diagnostics=diagnostics_config)

  def test_diagnostic_read_by_operators_after_their_reader_raises(self):
    # The surface operator called by `precip_and_evap` reads the value of
    # `p_plus_e`, which would not yet be updated if called first.
    diagnostics_config = demo_test_utils.MODEL_CONFIG['tendency_diagnostics']
    reordered = dict(reversed(diagnostics_config.items()))
    with self.assertRaisesRegex(ValueError, "'p_plus_e'.*must come before"):
      demo_test_utils.model_config(tendency_diagnostics=reordered)

  def test_water_budget_without_its_diagnostic_raises(self):
    config = demo_test_utils.model_config(tendency_diagnostics={})
    parts = config._build_parts(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    with self.assertRaisesRegex(ValueError, 'water budget needs exactly one'):
      config._build_components(parts)

  def test_reading_unknown_shared_randomness_raises(self):
    config = demo_test_utils.model_config(shared_randomness={})
    parts = config._build_parts(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    with self.assertRaisesRegex(
        ValueError, "reads shared random process 'observe_grf'"
    ):
      config._build_components(parts)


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
