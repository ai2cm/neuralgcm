"""Tests for `terrax_model`."""

from absl.testing import absltest
import coordax as cx
import dacite
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
import optax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import terrax_model
from neuralgcm.plus import test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import typing
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.training import data_loading
from terrax.training import trainer

_HOURS = 12
_DATA_TIMEDELTA = coordinates.TimeDelta(
    np.arange(_HOURS) * np.timedelta64(1, 'h')
)
# A training rollout of two model timesteps.
_ROLLOUT = coordinates.TimeDelta(np.array([0, 2]) * np.timedelta64(1, 'h'))


def _training_data():
  """Hourly pressure-level targets and ocean forcings."""
  grid = demo_test_utils.grids().model.lon_lat_grid
  pressure = test_utils.pressure_level_dataset(
      grid,
      coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS),
      # coordax fields hold jax_datetime values, but its signature omits them.
      cx.field(jdt.to_datetime(demo_test_utils.START)),  # pyrefly: ignore[bad-argument-type]
      _DATA_TIMEDELTA,
  )
  fields = {'era5:pressure': pressure} | demo_test_utils.forcings(_HOURS)
  return xarray_utils.ensure_time_axis(xarray_utils.to_xarray(fields))


def _timed_spec(variables, coord, timedelta):
  spec = {k: cx.coords.compose(timedelta, coord) for k in variables}
  return spec | {'time': timedelta}


class _NoMetricsSaver(trainer.OnlineMetricsSaver):

  def save(self, step, online_metrics):
    del step, online_metrics  # Unused.


def _trainer(model, experiment_dir: str) -> trainer.RolloutTrainer:
  """A trainer with one stage of two-step rollouts and the demo's optimizer."""
  grid = demo_test_utils.grids().model.lon_lat_grid
  pressure_volume = cx.coords.compose(
      coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS), grid
  )
  targets = [('era5:pressure', demo.CORE_PRESSURE_VARS, pressure_volume)]
  aggregator = aggregation.Aggregator(
      dims_to_reduce=('ensemble', 'batch', 'pressure', 'longitude', 'latitude'),
      weight_by=[],
      scale_by=[],
  )
  loss = evaluators.FlattenedEvaluator(
      evaluators.Evaluator(
          metrics={'crps': probabilistic_losses.CRPS()},
          aggregators={'crps': aggregator},
      )
  )
  queries_spec: data_specs.QueriesSpec = {
      key: {k: coord for k in variables} for key, variables, coord in targets
  }
  stage_kwargs = dict(
      inputs_spec={
          key: _timed_spec(variables, coord, _ROLLOUT)
          for key, variables, coord in targets
      },
      dynamic_inputs_spec={
          demo_test_utils.OCEAN_KEY: _timed_spec(
              demo.OCEAN_VARS + demo.ICE_VARS, grid, _ROLLOUT
          )
      },
      queries_spec=queries_spec,
      time_sample_offset=np.timedelta64(1, 'h'),
      batch_size_per_device=1,
      train_time_slice=None,
      eval_time_slice=None,
  )
  spmd_mesh = trainer.create_spmd_mesh(1, 1, 1, 1)
  training_mesh = trainer.create_training_mesh(spmd_mesh, {'horizontal': {}})
  return trainer.RolloutTrainer(
      experiment_dir=experiment_dir,
      model=model,
      data_loader=data_loading.DataLoader(
          all_data=_training_data(),
          parallelism_mesh=training_mesh,
          loading_partition_schema='horizontal',
      ),
      process_observations=transforms.Identity(),
      calibration_modules=None,
      train_schedule=trainer.TrainSchedule(
          stages=[trainer.TrainStage(duration=1, loss=loss, **stage_kwargs)]
      ),
      eval_schedule=trainer.EvalSchedule(
          stages=[
              trainer.EvalSchema(
                  cadence=1,
                  metrics_evaluator=None,
                  num_batches=0,
                  name='eval',
                  **stage_kwargs,
              )
          ]
      ),
      optimization_config=trainer.OptimizationConfig(
          optax.chain(
              optax.scale_by_adam(b1=0.9, b2=0.95, eps=1e-6),
              optax.scale_by_learning_rate(5e-4),
          ),
          ema_num_steps=100,
      ),
      initial_checkpoint=None,
      checkpoint_config=trainer.CheckpointConfig(
          save_interval_steps=10,
          keep_every_n_steps=10,
          model_config_str='{}',
      ),
      auto_restart_config=trainer.AutoRestartConfig(),
      remat_config=trainer.RematConfig(),
      ensemble_axis=cx.SizedAxis('ensemble', 2),
      online_metrics_saver=_NoMetricsSaver(),
  )


_TINY_NETWORK = {
    'type': 'epd',
    'config': {'hidden_size': 8, 'num_process_blocks': 1},
}
_TINY_FEATURES = ['lon_lat', 'orography', 'surface_embedding']


def _tiny_model() -> model_lib.Model:
  """A small model that reads forcings and samples a random process.

  It compiles in a fraction of the time of the demo model.
  """
  config = {
      'timesteps': {'timestep': '1h', 'dycore_substeps': 1},
      'grids': demo_test_utils.MODEL_CONFIG['grids'],
      'dycore': demo_test_utils.MODEL_CONFIG['dycore'],
      'features': {k: demo_test_utils.FEATURES[k] for k in _TINY_FEATURES},
      'learned_physics': {
          'network': _TINY_NETWORK,
          'tendency_scales': 'physics_tendency',
          'features': _TINY_FEATURES,
          'randomness': {'advance_grf': {}},
      },
      'operators': {
          'era5:pressure': {
              'type': 'pressure_levels',
              'config': {
                  'network': _TINY_NETWORK,
                  'variables': list(demo.CORE_PRESSURE_VARS),
                  'correction_scales': 'pressure_correction',
                  'pressure_levels': list(demo_test_utils.PRESSURE_LEVELS),
                  'features': ['lon_lat'],
              },
          },
      },
      'assimilation_sources': {
          'pressure': {
              'data_key': 'era5:pressure',
              'pressure_levels': list(demo_test_utils.PRESSURE_LEVELS),
          },
      },
  }
  return dacite.from_dict(
      model_lib.ModelConfig, config, config=dacite.Config(strict=True)
  ).build(parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0))


_BATCH = cx.SizedAxis('batch', 1)
_ENSEMBLE = cx.SizedAxis('ensemble', 2)


def _with_batch(tree):
  return jax.tree.map(
      lambda f: f.broadcast_like(cx.coords.compose(_BATCH, f.coordinate)),
      tree,
      is_leaf=cx.is_field,
  )


def _initialize(model: api.Model, inputs, forcings, rng) -> api.Model:
  """Vectorizes and initializes `model` as `RolloutTrainer` does."""
  batched = model.to_vectorized({
      typing.SimulationVariable: _BATCH,
      typing.DynamicInput: _BATCH,
  })
  batched.update_dynamic_inputs(forcings)
  ensemble = batched.to_vectorized({typing.SimulationVariable: _ENSEMBLE})
  # Its signature is hidden by the `ensure_unchanged_state_structure` decorator.
  ensemble.initialize_random_processes(rng)  # pyrefly: ignore[bad-argument-count]
  ensemble.assimilate(inputs)
  return ensemble


class TerraxModelTest(absltest.TestCase):

  def test_matches_model_per_ensemble_member(self):
    model = _tiny_model()
    adapter = terrax_model.TerraxModel(model)
    grid = demo_test_utils.grids().model.lon_lat_grid
    levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(
            grid,
            levels,
            # coordax fields hold jax_datetime values; its signature omits them.
            cx.field(jdt.to_datetime(demo_test_utils.START)),  # pyrefly: ignore[bad-argument-type]
        )
    }
    forcings = demo_test_utils.forcings()
    keys = jax.random.split(jax.random.key(42), _ENSEMBLE.size)
    pressure = cx.coords.compose(levels, grid)
    queries: typing.Queries = {
        'era5:pressure': {k: pressure for k in demo.CORE_PRESSURE_VARS}
    }
    steps = 2

    @nnx.jit
    def adapter_rollout(adapter, inputs, forcings, rng):
      vectorized = _initialize(adapter, inputs, forcings, rng)
      observations = []
      for _ in range(steps):
        vectorized.advance()
        observations.append(vectorized.observe(queries)['era5:pressure'])
      return observations

    @nnx.jit
    def model_rollout(model, key):
      state = model.initial_state(inputs, forcings, key)
      observations = []
      for _ in range(steps):
        state = model.step(state, forcings)
        observations.append(
            model.observe(state, queries, forcings)['era5:pressure']
        )
      return observations

    actual = adapter_rollout(
        adapter,
        _with_batch(inputs),
        _with_batch(forcings),
        cx.field(keys[None], _BATCH, _ENSEMBLE),
    )
    for member, key in enumerate(keys):
      expected = model_rollout(model, cx.field(key))
      for step in range(steps):
        for name, field in expected[step].items():
          with self.subTest(step=step, member=member, name=name):
            result = actual[step][name]
            dims = [d for d in result.dims if d not in ('batch', 'ensemble')]
            self.assertEqual(dims, list(field.dims))
            positions: dict[str | None, int] = {'batch': 0, 'ensemble': member}
            index = tuple(positions.get(d, slice(None)) for d in result.dims)
            # The adapter runs the members batched, which reorders float32
            # operations. Values near the kinks of the model's networks
            # amplify that at a few points to differences beyond 5% of a
            # field's spread on some CPUs, so the fields are compared by RMS:
            # it is at most 0.05% of the spread after two steps. Giving a
            # member another member's random key makes it 37% or more.
            data = np.asarray(field.data)
            rms = np.sqrt(np.mean((result.data[index] - data) ** 2))
            self.assertLess(rms, 0.05 * data.std())

  def test_trains_with_rollout_trainer(self):
    model = _tiny_model()
    initial = nnx.clone(nnx.state(model, nnx.Param))
    adapter = terrax_model.TerraxModel(model)
    experiment_dir = self.create_tempdir().full_path
    rollout_trainer = _trainer(adapter, experiment_dir)
    _, _, experiment_state = rollout_trainer.initialize_experiment()
    train_iter, train_step_fn, _ = (
        rollout_trainer.build_train_and_eval_iterators(0)
    )
    inputs, dynamic_data = next(train_iter)
    experiment_state, loss = train_step_fn(
        experiment_state, 0, inputs, dynamic_data
    )
    self.assertTrue(np.isfinite(loss))

    # The trained parameters are the plus model's parameters.
    _, params, _, _ = experiment_state
    nnx.update(adapter, params)
    changed = jax.tree.map(
        lambda a, b: bool(np.any(np.asarray(a) != np.asarray(b))),
        jax.tree.leaves(nnx.state(model, nnx.Param)),
        jax.tree.leaves(initial),
    )
    self.assertTrue(any(changed))


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
