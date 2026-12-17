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
from neuralgcm.plus import shared_values
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
from neuralgcm.plus.terrax_pending import diagnostics as pending_diagnostics
from neuralgcm.plus.scripts import make_demo_model_data
import pytest
from terrax.atmosphere import diagnostics as atm_diagnostics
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


_SST = 'sea_surface_temperature'
_PHYSICS_NOISE = 'physics_noise'
_CORRECTION_NOISE = 'correction_noise'
_OPERATOR_NOISE = 'operator_noise'


def _physics_noise_scales(ylm_map, dt, sim_units, n_fields=2):
  """Arguments of the random fields the test components read."""
  return dict(
      ylm_map=ylm_map,
      dt=dt,
      sim_units=sim_units,
      n_fields=n_fields,
      correlation_time_type=nnx.Param,
      correlation_length_type=nnx.Param,
  )


class _LearnedPhysics(nnx.Module):
  """State-dependent learned physics with a random process and a forcing.

  With `named`, the noise and the forcing are named values read from the
  inputs, as `Model` requires. Without, they are read from the state of the
  module, as in the reference model.
  """

  def __init__(self, ylm_map, dt, sim_units, rngs, named):
    self.ylm_map = ylm_map
    self.scale = nnx.Param(jnp.array(-1e-6))
    keys_to_coords = {_SST: ylm_map.lon_lat_grid}
    if not named:
      grf_cls = random_processes.VectorizedGaussianRandomField
      self.randomness = feature_transforms.RandomnessFeatures(
          random_process=grf_cls.with_range_of_scales(
              **_physics_noise_scales(ylm_map, dt, sim_units), rngs=rngs
          ),
          coord=ylm_map.ylm_grid,
          feature_name=_PHYSICS_NOISE,
      )
      self.forcing = feature_transforms.DynamicInputFeatures(
          [_SST],
          dynamic_io.DynamicInputSlice(
              keys_to_coords=keys_to_coords, observation_key=_FORCING_KEY
          ),
      )
    else:
      self.randomness = shared_values.SharedValueFeatures([_PHYSICS_NOISE])
      self.forcing = shared_values.ForcingValueFeatures(
          observation_key=_FORCING_KEY, keys_to_coords=keys_to_coords
      )

  def __call__(self, inputs):
    noise = self.randomness(inputs)[_PHYSICS_NOISE]
    noise = cx.field(jnp.asarray(noise.data).sum(axis=0), self.ylm_map.ylm_grid)
    sst = self.forcing(inputs)[_SST]
    tendencies = {
        k: self.scale.get_value() * v
        for k, v in inputs.items()
        if k not in ('time', _SST, _PHYSICS_NOISE, _SHARED_GRF)
    }
    tendencies['log_surface_pressure'] += 1e-7 * noise + 1e-12 * (
        self.ylm_map.to_modal(sst)
    )
    return tendencies


class _Correction(nnx.Module):
  """Assimilation correction with a parameter, a random process and a forcing.

  Corrects temperature and winds by a field built from the column-mean input
  temperature, noise and sea surface temperature. The noise and the forcing
  are read as in `_LearnedPhysics`.
  """

  def __init__(self, ylm_map, levels, dt, sim_units, rngs, named):
    self.ylm_map = ylm_map
    self.levels = levels
    self.scale = nnx.Param(jnp.array(1e-2))
    keys_to_coords = {_SST: ylm_map.lon_lat_grid}
    if not named:
      grf_cls = random_processes.VectorizedGaussianRandomField
      self.randomness = feature_transforms.RandomnessFeatures(
          random_process=grf_cls.with_range_of_scales(
              **_physics_noise_scales(ylm_map, dt, sim_units, n_fields=1),
              rngs=rngs,
          ),
          coord=ylm_map.ylm_grid,
          feature_name=_CORRECTION_NOISE,
      )
      self.forcing = feature_transforms.DynamicInputFeatures(
          [_SST],
          dynamic_io.DynamicInputSlice(
              keys_to_coords=keys_to_coords, observation_key=_FORCING_KEY
          ),
      )
    else:
      self.randomness = shared_values.SharedValueFeatures([_CORRECTION_NOISE])
      self.forcing = shared_values.ForcingValueFeatures(
          observation_key=_FORCING_KEY, keys_to_coords=keys_to_coords
      )

  def __call__(self, inputs):
    grid = self.ylm_map.lon_lat_grid
    temperature = jnp.asarray(inputs['temperature'].data)
    column_mean = temperature.mean(axis=tuple(range(temperature.ndim - 2)))
    ylm_grid = self.ylm_map.ylm_grid
    noise = self.randomness(inputs)[_CORRECTION_NOISE]
    noise = self.ylm_map.to_nodal(
        cx.field(jnp.asarray(noise.data).sum(axis=0), ylm_grid)
    )
    sst = self.forcing(inputs)[_SST]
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
  """Predicts evaporation, to be constrained by the water budget.

  Evaporation depends on normalized surface pressure and on samples of a
  random process shared with other components.
  """

  def __init__(self, ylm_map, randomness):
    self.ylm_map = ylm_map
    self.randomness = randomness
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
    return {'mean_evaporation_rate': cx.field(evaporation, grid)}


def _named_randomness(name, grids, dt, sim_units, n_fields=2, coord=None):
  """A random process whose sample a component reads as named value `name`."""
  grf_cls = pending_random_processes.FunctionalVectorizedGaussianRandomField
  grf = grf_cls.with_range_of_scales(
      **_physics_noise_scales(grids.model, dt, sim_units, n_fields)
  )
  return {
      name: shared_values.SharedRandomProcess(
          grf, grids.model.ylm_grid if coord is None else coord
      )
  }


def _stateful_randomness(
    name, grids, dt, sim_units, rngs, n_fields=2, coord=None
):
  """The same process read from its own state, as in the reference model."""
  grf_cls = random_processes.VectorizedGaussianRandomField
  return feature_transforms.RandomnessFeatures(
      random_process=grf_cls.with_range_of_scales(
          **_physics_noise_scales(grids.model, dt, sim_units, n_fields),
          rngs=rngs,
      ),
      coord=grids.model.ylm_grid if coord is None else coord,
      feature_name=name,
  )


def _physics_randomness(grids, dt, sim_units):
  """The random process `_LearnedPhysics` reads as a named value."""
  return _named_randomness(_PHYSICS_NOISE, grids, dt, sim_units)


def _coupled_components(grids, model_timesteps, sim_units, *, shared, seed=0):
  """Components coupled like the demo's surface and precipitation operators.

  A surface operator reads a random process and a precipitation plus
  evaporation diagnostic, and is also called by a tendency diagnostic, whose
  values a precipitation operator reads.

  Args:
    grids: Model grids.
    model_timesteps: Model timesteps.
    sim_units: Simulation units.
    shared: Whether coupled values are passed as named values, as `Model`
      requires, or by sharing modules, as the reference model allows.
    seed: Seed of parameters and random processes.

  Returns:
    The components.
  """
  grid = grids.model.lon_lat_grid
  dt = model_timesteps.physics_timestep
  scales = _physics_noise_scales(grids.model, dt, sim_units)
  extract_p_plus_e = atm_diagnostics.ExtractPrecipitationPlusEvaporation(
      ylm_map=grids.model,
      levels=grids.levels,
      moisture_species=test_utils.TRACER_NAMES,
      sim_units=sim_units,
  )
  constraint_keys = dict(
      var_to_constrain='mean_evaporation_rate',
      precipitation_key='precipitation',
      evaporation_key='mean_evaporation_rate',
  )

  def surface_operator(randomness, constraint):
    return observation_operators.TransformObservationOperator(
        transforms.Sequential([_Surface(grids.model, randomness), *constraint])
    )

  def precip_and_evap_arguments(surface):
    extract = atm_diagnostics.ExtractPrecipitationAndEvaporation(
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
    )
    return dict(
        extract=extract,
        extract_coords={k: grid for k in _INTERVAL_KEYS},
        interval=np.timedelta64(1, 'h'),
        resolution=np.timedelta64(30, 'm'),
    )

  tendency_diagnostics: dict[str, pending_diagnostics.FunctionalDiagnostic]
  if shared:
    grf_cls = pending_random_processes.FunctionalVectorizedGaussianRandomField
    surface = surface_operator(
        shared_values.SharedValueFeatures([_SHARED_GRF]),
        [
            transforms.MergeFromSource(
                shared_values.SharedValueFeatures([_P_PLUS_E])
            ),
            shared_values.ConstrainWaterBudget(
                p_plus_e_key=_P_PLUS_E, **constraint_keys
            ),
        ],
    )
    tendency_diagnostics = {
        'p_plus_e': pending_diagnostics.FunctionalInstantDiagnostic(
            extract_p_plus_e, {_P_PLUS_E: grid}
        ),
        'precip_and_evap': pending_diagnostics.FunctionalIntervalDiagnostic(
            **precip_and_evap_arguments(surface)
        ),
    }
    precip_features = shared_values.SharedValueFeatures(_INTERVAL_KEYS)
    physics = _LearnedPhysics(grids.model, dt, sim_units, nnx.Rngs(seed), True)
    physics_randomness = _physics_randomness(grids, dt, sim_units)
    shared_randomness = {
        _SHARED_GRF: shared_values.SharedRandomProcess(
            grf_cls.with_range_of_scales(**scales), grid
        )
    }
  else:
    grf = random_processes.VectorizedGaussianRandomField.with_range_of_scales(
        **scales, rngs=nnx.Rngs(seed + 2)
    )
    p_plus_e = diagnostics.InstantDiagnostic(
        extract_p_plus_e, {_P_PLUS_E: grid}
    )
    surface = surface_operator(
        feature_transforms.RandomnessFeatures(
            random_process=grf, coord=grid, feature_name=_SHARED_GRF
        ),
        [
            atm_transforms.ConstrainWaterBudget(
                p_plus_e_diagnostic=p_plus_e, **constraint_keys
            )
        ],
    )
    precip_and_evap = diagnostics.IntervalDiagnostic(
        **precip_and_evap_arguments(surface)
    )
    tendency_diagnostics = {
        # The reference model's stateful diagnostics, which subclass the stateless
        # ones once terrax_pending.diagnostics is replaced by terrax's own.
        'p_plus_e': p_plus_e,  # pyrefly: ignore[bad-assignment]
        'precip_and_evap': precip_and_evap,  # pyrefly: ignore[bad-assignment]
    }
    precip_features = feature_transforms.DiagnosticValueFeatures(
        precip_and_evap
    )
    physics = _LearnedPhysics(grids.model, dt, sim_units, nnx.Rngs(seed), False)
    physics_randomness = {}
    shared_randomness = {}
  return model_lib._ModelComponents(
      learned_physics=physics,
      learned_physics_randomness=physics_randomness,
      tendency_diagnostics=tendency_diagnostics,
      operators={
          'surface': surface,
          'precip': observation_operators.TransformObservationOperator(
              precip_features
          ),
      },
      shared_randomness=shared_randomness,
  )


def _components(
    grids,
    model_timesteps,
    sim_units,
    seed=0,
    with_correction=False,
    correction_timedelta=None,
    correction_cls=None,
    named=True,
):
  """Components of the test model.

  Args:
    grids: Model grids.
    model_timesteps: Model timesteps.
    sim_units: Simulation units.
    seed: Seed of parameters and random processes.
    with_correction: Whether to add an assimilation correction.
    correction_timedelta: Input timedeltas of the correction.
    correction_cls: Class of the correction, by default `_Correction`.
    named: Whether learned physics and the correction read named values, as
      `Model` requires, or the state of their modules, as in the reference
      model.

  Returns:
    The components.
  """
  ylm_grid = grids.model.ylm_grid
  dt = model_timesteps.physics_timestep
  if named:
    instant_cls = pending_diagnostics.FunctionalInstantDiagnostic
    interval_cls = pending_diagnostics.FunctionalIntervalDiagnostic
  else:
    instant_cls = diagnostics.InstantDiagnostic
    interval_cls = diagnostics.IntervalDiagnostic
  corrections: dict[str, initializers.AssimilationCorrection] = {}
  if with_correction:
    corrections[_SOURCE] = initializers.AssimilationCorrection(
        (correction_cls or _Correction)(
            grids.model,
            grids.levels,
            model_timesteps.physics_timestep,
            sim_units,
            nnx.Rngs(seed + 1),
            named,
        ),
        (
            _named_randomness(_CORRECTION_NOISE, grids, dt, sim_units, 1)
            if named
            else {}
        ),
        _timedelta_coord(correction_timedelta),
    )
  return model_lib._ModelComponents(
      learned_physics=_LearnedPhysics(
          grids.model,
          model_timesteps.physics_timestep,
          sim_units,
          nnx.Rngs(seed),
          named,
      ),
      learned_physics_randomness=(
          _physics_randomness(grids, dt, sim_units) if named else {}
      ),
      tendency_diagnostics={
          # The reference model's stateful diagnostics, which subclass the stateless
          # ones once terrax_pending.diagnostics is replaced by terrax's own.
          # pyrefly: ignore[bad-assignment]
          'instant': instant_cls(
              _Extract('log_surface_pressure', 'lsp_tendency'),
              {'lsp_tendency': ylm_grid},
          ),
          # pyrefly: ignore[bad-assignment]
          'interval': interval_cls(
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
        named=False,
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
      # The reference's components are built with stateful diagnostics.
      tendency_diagnostics=components.tendency_diagnostics,  # pyrefly: ignore[bad-argument-type]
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

  def test_learned_physics_holding_state_raises(self):
    # Learned physics that reads its own forcing and random process variables,
    # as in the reference model, which nothing would set or advance.
    components = functools.partial(_components, named=False)
    with self.assertRaisesRegex(
        ValueError, 'Learned physics holds state at.*dynamic_input_module'
    ):
      _assemble(_config(separate_dycore=False), components)

  def test_diagnostic_holding_state_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      # The stateful diagnostic of the reference model, which nothing resets.
      built.tendency_diagnostics = {
          # A stateful diagnostic is not of the type the model takes; it is given to
          # check that the model also rejects it when built.
          # pyrefly: ignore[bad-assignment]
          'stateful': diagnostics.InstantDiagnostic(
              _Extract('log_surface_pressure', 'lsp_tendency'),
              {'lsp_tendency': grids.model.ylm_grid},
          )
      }
      return built

    with self.assertRaisesRegex(
        ValueError, "Tendency diagnostic 'stateful' holds state at"
    ):
      _assemble(_config(separate_dycore=False), components)

  def test_named_value_with_prognostic_name_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _coupled_components(
          grids, model_timesteps, sim_units, shared=True
      )
      other = _coupled_components(
          grids, model_timesteps, sim_units, shared=True, seed=1
      )
      built.shared_randomness['temperature'] = other.shared_randomness[
          _SHARED_GRF
      ]
      return built

    model = _build_coupled(components=components)
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    with self.assertRaisesRegex(
        ValueError, r"\['temperature'\] have the names of prognostics"
    ):
      model.step(state, _forcings(grids))
    # Operators read named values and prognostics from the same inputs too.
    with self.assertRaisesRegex(
        ValueError, r"\['temperature'\] have the names of prognostics"
    ):
      model.observe(state, _coupled_queries(grids), _forcings(grids))

  def test_diagnostic_value_with_prognostic_name_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.tendency_diagnostics = {
          'instant': pending_diagnostics.FunctionalInstantDiagnostic(
              _Extract('log_surface_pressure', 'temperature'),
              {'temperature': grids.model.ylm_grid},
          )
      }
      return built

    model = _assemble(_config(separate_dycore=False), components)
    grids = test_utils.small_grids(False)
    state = _initial_state(model, grids)
    with self.assertRaisesRegex(
        ValueError, r"\['temperature'\] have the names of prognostics"
    ):
      model.step(state, _forcings(grids))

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

  def test_operator_with_own_randomness_matches_reference_model(self):
    grids = test_utils.small_grids(False)
    grid = grids.model.lon_lat_grid

    def components(grids, model_timesteps, sim_units, named=True):
      built = _components(grids, model_timesteps, sim_units, named=named)
      dt = model_timesteps.physics_timestep
      if named:
        features = shared_values.SharedValueFeatures([_OPERATOR_NOISE])
        built.operator_randomness = {
            'noise': _named_randomness(
                _OPERATOR_NOISE, grids, dt, sim_units, coord=grid
            )
        }
      else:
        features = _stateful_randomness(
            _OPERATOR_NOISE, grids, dt, sim_units, nnx.Rngs(3), coord=grid
        )
      built.operators = {
          'noise': observation_operators.TransformObservationOperator(features)
      }
      return built

    model = _assemble(_config(separate_dycore=False), components)
    reference = _reference_model(
        model,
        components=components(
            grids, model.timesteps, test_utils.SIM_UNITS, named=False
        ),
    )
    inputs = _inputs(grids)
    forcings = _forcings(grids)
    rng = cx.field(jax.random.key(42))
    rngs = demo_test_utils.model_rngs(rng)

    state = model.initial_state(inputs, forcings, rng)
    reference.assimilate(inputs)
    demo_test_utils.sample_random_processes(
        reference.learned_physics, rngs.physics
    )
    # The key of the operators is split across the prognostics operator and
    # this one.
    self.assertEqual(list(model.operators), ['atmosphere_prognostics', 'noise'])
    _, noise_rng = cx.cmap(lambda k: tuple(jax.random.split(k, 2)))(
        rngs.operators
    )
    demo_test_utils.sample_random_processes(
        reference.operators['noise'], noise_rng
    )
    reference.update_dynamic_inputs(forcings)

    queries: typing.Queries = {
        'nondim_noise': {
            _OPERATOR_NOISE: cx.coords.compose(cx.SizedAxis('grf', 2), grid)
        }
    }
    samples = []
    for step in range(3):
      with self.subTest(step=step):
        actual = model.observe(state, queries, forcings)['nondim_noise']
        expected = reference.observe(queries)['nondim_noise']
        _assert_fields_equal(self, actual, expected)
        samples.append(np.asarray(actual[_OPERATOR_NOISE].data))
        state = model.step(state, forcings)
        reference.advance()
    # The operator's random process advances with the model.
    self.assertFalse(np.array_equal(samples[0], samples[1]))

  def test_randomness_of_unknown_operator_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.operator_randomness = {
          'missing': _named_randomness(
              _OPERATOR_NOISE,
              grids,
              model_timesteps.physics_timestep,
              sim_units,
          )
      }
      return built

    with self.assertRaisesRegex(
        ValueError, r"operators \['missing'\] that the model does not have"
    ):
      _assemble(_config(separate_dycore=False), components)

  def test_operator_holding_state_raises(self):
    def components(grids, model_timesteps, sim_units):
      built = _components(grids, model_timesteps, sim_units)
      built.operators = {
          'noise': observation_operators.TransformObservationOperator(
              _stateful_randomness(
                  _OPERATOR_NOISE,
                  grids,
                  model_timesteps.physics_timestep,
                  sim_units,
                  nnx.Rngs(3),
              )
          )
      }
      return built

    with self.assertRaisesRegex(ValueError, "Operator 'noise' holds state at"):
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

  def test_correction_holding_state_raises(self):

    def components(grids, model_timesteps, sim_units):
      built = _components(
          grids, model_timesteps, sim_units, with_correction=True
      )
      # The correction of the reference model, which reads its own forcing
      # and random process variables.
      stateful = _components(
          grids, model_timesteps, sim_units, with_correction=True, named=False
      )
      built.assimilation_corrections = stateful.assimilation_corrections
      return built

    with self.assertRaisesRegex(
        ValueError, 'Assimilation correction holds state at'
    ):
      _assemble(_config(False, source=_source()), components)

  def test_correction_reading_unknown_named_value_raises(self):

    def components(grids, model_timesteps, sim_units):
      built = _components(
          grids, model_timesteps, sim_units, with_correction=True
      )
      correction = built.assimilation_corrections[_SOURCE]
      built.assimilation_corrections[_SOURCE] = dataclasses.replace(
          correction, randomness={}
      )
      return built

    with self.assertRaisesRegex(
        ValueError,
        "Assimilation correction of 'era5:pressure'"
        f' reads.*{_CORRECTION_NOISE}',
    ):
      _assemble(_config(False, source=_source()), components)

  def test_correction_reading_forcing_it_does_not_declare_raises(self):
    # Learned physics declares the forcing, but the model slices for the
    # correction only the forcings the correction declares itself.

    def components(grids, model_timesteps, sim_units):
      built = _components(
          grids, model_timesteps, sim_units, with_correction=True
      )
      correction = built.assimilation_corrections[_SOURCE]
      built.assimilation_corrections[_SOURCE] = dataclasses.replace(
          correction,
          module=shared_values.SharedValueFeatures([_SST]),
          randomness={},
      )
      return built

    with self.assertRaisesRegex(
        ValueError,
        f"Assimilation correction of 'era5:pressure' reads.*{_SST}",
    ):
      _assemble(_config(False, source=_source()), components)

  def test_model_holds_no_simulation_state(self):
    model = _build(False, source=_source())
    held = nnx.state(
        model, nnx.Any(typing.SimulationVariable, typing.DynamicInput)
    )
    self.assertEqual(jax.tree.leaves(held), [])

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
    # Typed as the operator base class; here it is a
    # TransformObservationOperator.
    grf = components.operators['surface'].transform.transforms[0].randomness.random_process  # pyrefly: ignore[missing-attribute]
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
    # Typed as the operator base class; these are the test's modules.
    surface = model.operators['surface'].transform  # pyrefly: ignore[missing-attribute]
    self.assertIs(
        diagnostic.extract.observation_operator.transform,  # pyrefly: ignore[missing-attribute]
        surface,
    )
    grads = nnx.grad(loss)(model)
    scale_grad = grads['operators']['surface']['transform']['transforms'][0][
        'scale'
    ]
    self.assertNotEqual(float(scale_grad.get_value()), 0.0)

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
    inputs = _inputs(grids)['nondim_atmosphere_prognostics']
    query = {'mean_evaporation_rate': grids.model.lon_lat_grid}
    with self.assertRaisesRegex(
        ValueError, 'only passed when called by a model'
    ):
      model.operators['surface'].observe(inputs, query)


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
