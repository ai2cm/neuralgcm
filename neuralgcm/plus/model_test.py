"""Equivalence tests of `Model` against the reference hybrid model."""

import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from neuralgcm.base import operator_utils
from neuralgcm.hybrid import atmosphere as hybrid_atmosphere
from neuralgcm.plus import dycore as dycore_lib
from neuralgcm.plus import initializers
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import orography
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import random_processes
from terrax.core import time_integrators
from terrax.core import typing

_FORCING_KEY = 'ocean'
_CONTEXT_FILTER = typing.SimulationVariable
_START = '2020-01-01T00:00'
_SOURCE = 'pressure'
_DATA_PRESSURE_LEVELS = (200, 300, 500, 700, 850, 1000)
_SOURCE_PRESSURE_LEVELS = [300.0, 500.0, 850.0, 1000.0]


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


def _components(
    grids,
    model_timesteps,
    sim_units,
    seed=0,
    with_correction=False,
    correction_cls=None,
):
  ylm_grid = grids.model.ylm_grid
  corrections: dict[str, nnx.Module] = {}
  if with_correction:
    corrections[_SOURCE] = (correction_cls or _Correction)(
        grids.model,
        grids.levels,
        model_timesteps.physics_timestep,
        sim_units,
        nnx.Rngs(seed + 1),
    )
  return model_lib.ModelComponents(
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
      assimilation_sources={} if source is None else {_SOURCE: source},
      remat=remat,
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
  return _config(separate_dycore, remat, source).build(
      parallelism.Mesh(),
      test_utils.orography_dataset(
          test_utils.small_grids(separate_dycore).model.lon_lat_grid
      ),
      functools.partial(
          _components,
          with_correction=with_correction,
          correction_cls=correction_cls,
      ),
      nnx.Rngs(0),
  )


def _reference_model(model, remat: model_lib.Remat = 'none', source=None):
  """The reference model with the same components and settings as `model`."""
  dycore = model.physics_step.dycore
  model_timesteps = model.timesteps
  grids = test_utils.small_grids(dycore.to_dycore is not None)
  separate = grids.has_separate_dycore_grid
  orographies = orography.OrographyConfig().build(
      grids,
      test_utils.orography_dataset(grids.model.lon_lat_grid),
      test_utils.SIM_UNITS,
      nnx.Rngs(0),
  )
  components = _components(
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
        correction=components.assimilation_corrections[_SOURCE],  # pyrefly: ignore[bad-argument-type]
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
      remat_substep=(remat == 'physics_step'),
      remat_to_aggregate=(remat == 'aggregation'),
      remat_advance=(remat == 'timestep'),
      mesh=grids.model.mesh,
      sim_units=test_utils.SIM_UNITS,
      assimilation_sources=sources,
  )


def _correction_timedelta(source):
  if source.correction_timedelta is None:
    return None
  deltas = [timesteps.parse_timedelta(t) for t in source.correction_timedelta]
  return coordinates.TimeDelta(np.array(deltas))


def _init_random_processes(module, rng):
  """Samples random processes of `module` as `NnxAdapter.init_context` does.

  The reference model's `initialize_random_processes` samples all of its
  processes from one key, while the plus model gives learned physics and each
  initializer its own key, so the reference must be sampled per module.
  """
  processes = module_utils.retrieve_subclass_modules(
      module, random_processes.RandomProcessModule
  )
  keys = cx.cmap(lambda k: tuple(jax.random.split(k, len(processes))))(rng)
  for process, key in zip(processes, keys):
    process.unconditional_sample(key)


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
    physics_rng, _, _ = cx.cmap(lambda k: tuple(jax.random.split(k, 3)))(rng)
    # ensure_unchanged_state_structure hides the method's signature.
    reference.initialize_random_processes(physics_rng)  # pyrefly: ignore[bad-argument-count]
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
    physics_rng, _, _ = cx.cmap(lambda k: tuple(jax.random.split(k, 3)))(rng)
    # ensure_unchanged_state_structure hides the method's signature.
    reference.initialize_random_processes(physics_rng)  # pyrefly: ignore[bad-argument-count]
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
      _config(separate_dycore=False).build(
          parallelism.Mesh(),
          test_utils.orography_dataset(grids.model.lon_lat_grid),
          components,
          nnx.Rngs(0),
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
    grids = test_utils.small_grids(False)

    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.operators = {
          key: operator_utils.primitive_equations_state_operator(grids.model)
      }
      return built

    with self.assertRaisesRegex(ValueError, repr(key)):
      _config(separate_dycore=False).build(
          parallelism.Mesh(),
          test_utils.orography_dataset(grids.model.lon_lat_grid),
          components,
          nnx.Rngs(0),
      )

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


def _source(correction_timedelta=None):
  return initializers.AssimilationSourceConfig(
      pressure_levels=_SOURCE_PRESSURE_LEVELS,
      correction_timedelta=correction_timedelta,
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
    split_three = lambda k: tuple(jax.random.split(k, 3))
    physics_rng, _, initializer_rng = cx.cmap(split_three)(rng)
    _init_random_processes(reference.learned_physics, physics_rng)
    _init_random_processes(
        reference.assimilation_sources[_SOURCE].correction, initializer_rng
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

  def test_correction_without_source_raises(self):
    with self.assertRaisesRegex(ValueError, 'no assimilation source'):
      _build(False, with_correction=True)

  def test_correction_sharing_state_with_physics_raises(self):
    grids = test_utils.small_grids(False)

    def components(grids, model_timesteps, sim_units):
      built = _components(
          grids, model_timesteps, sim_units, with_correction=True
      )
      # Both are typed nnx.Module; here they are _Correction and _LearnedPhysics.
      built.assimilation_corrections[_SOURCE].grf = built.learned_physics.grf  # pyrefly: ignore[missing-attribute]
      return built

    with self.assertRaisesRegex(ValueError, 'shares mutable state'):
      _config(False, source=_source()).build(
          parallelism.Mesh(),
          test_utils.orography_dataset(grids.model.lon_lat_grid),
          components,
          nnx.Rngs(0),
      )

  def test_correction_timedelta_without_correction_raises(self):
    with self.assertRaisesRegex(ValueError, 'requires a correction'):
      _build(False, source=_source(['-6h', '0h']), with_correction=False)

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
        assimilation_sources={'a': _source(), 'b': _source()},
    )
    grids = test_utils.small_grids(False)
    with self.assertRaisesRegex(ValueError, 'distinct datasets'):
      config.build(
          parallelism.Mesh(),
          test_utils.orography_dataset(grids.model.lon_lat_grid),
          functools.partial(_components, with_correction=False),
          nnx.Rngs(0),
      )

  def test_correction_timedelta_must_include_zero(self):
    with self.assertRaisesRegex(ValueError, 'must include 0'):
      _source(['-6h'])

  def test_nondim_data_key_raises(self):
    with self.assertRaisesRegex(ValueError, 'physical units'):
      initializers.AssimilationSourceConfig(data_key='nondim_era5')

  def test_empty_pressure_levels_raises(self):
    with self.assertRaisesRegex(ValueError, 'must not be empty'):
      initializers.AssimilationSourceConfig(pressure_levels=[])


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
