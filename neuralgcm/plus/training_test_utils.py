"""A small model and a terrax trainer of it, for tests of training.

`tiny_model` reads forcings and samples a random process like the demo model,
but compiles in a fraction of its time. `rollout_trainer` trains a model with
terrax's `RolloutTrainer` on `training_data`, two-step rollouts scored by CRPS.
"""

import coordax as cx
import dacite
from flax import nnx
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
import optax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus import training
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from terrax.core import api
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import xarray_utils
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.training import data_loading
from terrax.training import trainer

ENSEMBLE = cx.SizedAxis('ensemble', 2)
EMA_NUM_STEPS = 100
# The optimizer of the demo training configuration.
DEMO_OPTIMIZER = optax.chain(
    optax.scale_by_adam(b1=0.9, b2=0.95, eps=1e-6),
    optax.scale_by_learning_rate(5e-4),
)
HOURS = 12
DATA_TIMEDELTA = coordinates.TimeDelta(
    np.arange(HOURS) * np.timedelta64(1, 'h')
)
# A training rollout of two model timesteps.
ROLLOUT = coordinates.TimeDelta(np.array([0, 2]) * np.timedelta64(1, 'h'))


def training_data():
  """Hourly pressure-level targets and ocean forcings."""
  grid = demo_test_utils.grids().model.lon_lat_grid
  pressure = test_utils.pressure_level_dataset(
      grid,
      coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS),
      # coordax fields hold jax_datetime values, but its signature omits them.
      cx.field(jdt.to_datetime(demo_test_utils.START)),  # pyrefly: ignore[bad-argument-type]
      DATA_TIMEDELTA,
  )
  fields = {'era5:pressure': pressure} | demo_test_utils.forcings(HOURS)
  return xarray_utils.ensure_time_axis(xarray_utils.to_xarray(fields))


def _timed_spec(variables, coord, timedelta):
  spec = {k: cx.coords.compose(timedelta, coord) for k in variables}
  return spec | {'time': timedelta}


class _NoMetricsSaver(trainer.OnlineMetricsSaver):

  def save(self, step, online_metrics):
    del step, online_metrics  # Unused.


def rollout_trainer(
    model: api.Model,
    experiment_dir: str,
    optimizer: optax.GradientTransformation = DEMO_OPTIMIZER,
    trainable_parameters_filter: nnx.filterlib.Filter = nnx.Param,
) -> trainer.RolloutTrainer:
  """A trainer with one stage of two-step rollouts, scored by CRPS.

  Args:
    model: The model to train.
    experiment_dir: Directory of the trainer's checkpoints.
    optimizer: Optimizer of the model's parameters.
    trainable_parameters_filter: Filter of the trainable parameters, by their
      paths in the trainer, which prefix those in `model` with 'model'.
  """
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
          key: _timed_spec(variables, coord, ROLLOUT)
          for key, variables, coord in targets
      },
      dynamic_inputs_spec={
          demo_test_utils.OCEAN_KEY: _timed_spec(
              demo.OCEAN_VARS + demo.ICE_VARS, grid, ROLLOUT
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
          all_data=training_data(),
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
          optimizer, ema_num_steps=EMA_NUM_STEPS
      ),
      initial_checkpoint=None,
      checkpoint_config=trainer.CheckpointConfig(
          save_interval_steps=10,
          keep_every_n_steps=10,
          model_config_str='{}',
      ),
      auto_restart_config=trainer.AutoRestartConfig(),
      remat_config=trainer.RematConfig(),
      ensemble_axis=ENSEMBLE,
      online_metrics_saver=_NoMetricsSaver(),
      trainable_parameters_filter=trainable_parameters_filter,
  )


TINY_NETWORK = {
    'type': 'epd',
    'config': {'hidden_size': 8, 'num_process_blocks': 1},
}
TINY_FEATURES = ['lon_lat', 'orography', 'surface_embedding']


def plus_trainer(
    stage: trainer.TrainStage,
    optimizer: optax.GradientTransformation,
    **kwargs,
) -> training.Trainer:
  """Returns a `Trainer` of `stage` of a `rollout_trainer`.

  It does not skip non-finite steps, as `RolloutTrainer` does not.

  Args:
    stage: Stage whose loss, queries and ensemble seed the trainer uses.
    optimizer: Optimizer of the trainer.
    **kwargs: Other arguments of `Trainer`, which needs `ema_num_steps`.
  """
  return training.Trainer(
      optimizer=optimizer,
      # Typed to allow nested evaluators; this stage's loss is not nested.
      loss=stage.loss,  # pyrefly: ignore[bad-argument-type]
      queries_spec=stage.queries_spec,
      ensemble_axis=ENSEMBLE,
      random_process_rng_seed=stage.random_process_rng_seed,
      skip_non_finite=False,
      **kwargs,
  )


def tiny_model_config() -> dict:
  """Config of a small model that reads forcings and samples a random process.

  It compiles in a fraction of the time of the demo model.
  """
  return {
      'timesteps': {'timestep': '1h', 'dycore_substeps': 1},
      'grids': demo_test_utils.MODEL_CONFIG['grids'],
      'dycore': demo_test_utils.MODEL_CONFIG['dycore'],
      'features': {k: demo_test_utils.FEATURES[k] for k in TINY_FEATURES},
      'learned_physics': {
          'network': TINY_NETWORK,
          'tendency_scales': 'physics_tendency',
          'features': {
              'names': TINY_FEATURES,
              'random_fields': ['advance_grf'],
          },
      },
      'random_fields': {'advance_grf': {}},
      'operators': {
          'era5:pressure': {
              'type': 'pressure_levels',
              'config': {
                  'network': TINY_NETWORK,
                  'variables': list(demo.CORE_PRESSURE_VARS),
                  'correction_scales': 'pressure_correction',
                  'pressure_levels': list(demo_test_utils.PRESSURE_LEVELS),
                  'features': {'names': ['lon_lat']},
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


def tiny_model() -> model_lib.Model:
  """The model of `tiny_model_config`."""
  return dacite.from_dict(
      model_lib.ModelConfig,
      tiny_model_config(),
      config=dacite.Config(strict=True),
  ).build(parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0))


def with_nan(inputs, keys, initial: bool):
  """Returns `inputs` with NaN targets of the datasets `keys`.

  NaN targets make the loss NaN, but not its gradient. With `initial`, values
  at the initial time are NaN too, which makes the gradient NaN.
  """

  def replace(field):
    deltas = cx.coords.extract(field.coordinate, coordinates.TimeDelta).deltas
    shape = [1] * field.ndim
    shape[list(field.dims).index('timedelta')] = -1
    zero = np.timedelta64(0, 's')
    masked = (deltas >= zero if initial else deltas > zero).reshape(shape)
    return cx.field(jnp.where(masked, np.nan, field.data), field.coordinate)

  return {
      key: (
          {
              name: replace(f) if name != 'time' else f
              for name, f in values.items()
          }
          if key in keys
          else values
      )
      for key, values in inputs.items()
  }
