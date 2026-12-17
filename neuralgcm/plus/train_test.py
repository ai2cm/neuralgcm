"""Tests of training a model from a YAML configuration."""

import copy
import dataclasses
import inspect
import json
import os
import shutil
from typing import Any, TypeVar
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
import coordax as cx
import dacite
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from terrax.core import coordinates
from terrax.core import normalizations
from terrax.core import parallelism
from terrax.core import xarray_utils
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import trainer
import xarray
import yaml

# The training of the demo configuration, as `TrainConfig` entries.
DEMO_TRAINING = demo_test_utils.demo_training()
_GRID = coordinates.LonLatGrid.TL63()
_DEMO_COORDS = {
    'era5:pressure': cx.coords.compose(
        coordinates.PressureLevels.with_era5_levels(), _GRID
    ),
    'era5:surface': _GRID,
    'era5:precip': _GRID,
}
_DEMO_TARGETS = {
    'era5:pressure': demo.CORE_PRESSURE_VARS,
    'era5:surface': demo.CORE_SURFACE_VARS,
    'era5:precip': demo.PRECIP_VARS,
}


def _demo_trainer_kwargs() -> dict:
  """Returns the arguments the demo configuration builds its trainer with."""
  kwargs = {}

  def capture(**k):
    kwargs.update(k)

  with (
      mock.patch.object(trainer, 'RolloutTrainer', capture),
      mock.patch.object(demo, 'construct_model', lambda **k: None),
      mock.patch.object(xarray, 'open_zarr', lambda *a, **k: xarray.Dataset()),
  ):
    demo.get_config(
        pressure_era5_path='',
        surface_era5_path='',
        precip_era5_path='',
        ensemble_shards=1,
    )
  return kwargs


def _dataset(names, coord) -> xarray.Dataset:
  """A dataset of zeros on `coord` at two times."""
  timedelta = coordinates.TimeDelta(np.arange(2) * np.timedelta64(6, 'h'))
  # coordax fields hold jax_datetime values, but its signature omits them.
  start = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
  fields = {
      v: cx.field(
          np.zeros(cx.coords.compose(timedelta, coord).shape, np.float32),
          timedelta,
          coord,
      )
      for v in names
  }
  fields['time'] = start + timedelta.fields['timedelta']
  data = xarray_utils.ensure_time_axis(xarray_utils.to_xarray({'': fields}))
  return data['']


def _canonical(spec):
  """`spec` with each coordinate composed of its parts, dropping scalars."""
  return jax.tree.map(
      lambda c: cx.coords.compose(*c.coordinates),
      spec,
      is_leaf=lambda x: isinstance(x, cx.CartesianProduct),
  )


def _demo_mesh() -> parallelism.Mesh:
  """Returns the mesh train.py derives for the demo on the test's devices."""
  return train.Parallelism().build(DEMO_TRAINING['ensemble_size'])


T = TypeVar('T')


def _parse(cls: type[T], key: str) -> T:
  return dacite.from_dict(
      cls, DEMO_TRAINING[key], config=dacite.Config(strict=True)
  )


def _parse_list(cls: type[T], key: str) -> list[T]:
  config = dacite.Config(strict=True)
  return [dacite.from_dict(cls, v, config=config) for v in DEMO_TRAINING[key]]


def _calibration_datasets(stage: trainer.TrainStage, days: int) -> dict:
  """Datasets of the variables of `stage`, every 6 hours from 2005-01-01.

  Pressure-level variables and ocean forcings have physical values, which the
  model is stepped from; other variables are zeros.
  """
  count = days * 4
  interval = np.timedelta64(6, 'h')
  timedelta = coordinates.TimeDelta(np.arange(count) * interval)
  # coordax fields hold jax_datetime values, but its signature omits them.
  start = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
  grid = demo_test_utils.grids().model.lon_lat_grid
  levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
  values = {
      'era5:pressure': test_utils.pressure_level_dataset(
          grid, levels, start, timedelta
      )
  }
  hourly = demo_test_utils.forcings(count * 6)['era5:ocean_surface']
  values['era5:ocean_surface'] = {
      k: f.isel(timedelta=slice(None, None, 6)) for k, f in hourly.items()
  }
  fields = {}
  for key, spec in (stage.inputs_spec | stage.dynamic_inputs_spec).items():
    fields[key] = {'time': start + timedelta.fields['timedelta']}
    for name, coord in spec.items():
      if name == 'time':
        continue
      spatial = [
          c
          for c in cx.coords.canonicalize(coord)
          if not isinstance(c, coordinates.TimeDelta)
      ]
      zeros = np.zeros(cx.coords.compose(timedelta, *spatial).shape)
      default = cx.field(zeros.astype(np.float32), timedelta, *spatial)
      fields[key][name] = values.get(key, {}).get(name, default)
  datasets = xarray_utils.ensure_time_axis(xarray_utils.to_xarray(fields))
  # Shift from the start of the test's data to the demo's calibration period.
  shift = np.datetime64(demo_test_utils.START) - np.datetime64('2005-01-01')
  return {
      key: dataset.assign_coords(time=dataset.time.values - shift)
      for key, dataset in datasets.items()
  }


def _write_config(root: str) -> str:
  """Writes data, model data and a training config to `root`."""
  datasets = {}
  for key, dataset in training_test_utils.training_data().items():
    path = os.path.join(root, f'{key.replace(":", "_")}.nc')
    dataset.to_netcdf(path)
    datasets[key] = path
  model_data = demo_test_utils.model_data()
  surface_path = os.path.join(root, 'surface.nc')
  model_data.surface.to_netcdf(surface_path)
  scales = {}
  for name, table in model_data.scales.items():
    scales[name] = os.path.join(root, f'scale_{name}.nc')
    table.to_netcdf(scales[name])
  config = {
      'experiment_dir': os.path.join(root, 'experiment'),
      'model': training_test_utils.tiny_model_config(),
      'model_data': {'surface_path': surface_path, 'scales': scales},
      # The data is too small to shuffle over the test's devices, whose
      # shards of the batch would get no samples. Batches have a sample on
      # each device of the batch axis of the test's 8 devices, the others
      # sharding ensembles of 2.
      'data': {
          'datasets': datasets,
          'time_sample_offset': '1h',
          'batch_size': 4,
          'shuffle_buffer_size': 0,
      },
      'loss': {
          'targets': {
              'era5:pressure': {
                  'variables': {v: 1.0 for v in demo.CORE_PRESSURE_VARS},
                  'scales': 'pressure_correction',
              },
          },
          'spectral': True,
          'wavenumber_weighting': {'cutoff_wavenumber': 20.0},
          'wavenumber_scaling_power': 0.5,
          'lead_time_scaling': {'base_squared_error_in_hours': 18.0},
      },
      # Two stages, so that a run can resume between them. The second scores
      # rollouts after a pushforward.
      'stages': [
          {'steps': 1, 'rollout': '2h'},
          {'steps': 1, 'rollout': '2h', 'pushforward': '2h'},
      ],
      'calibration': {
          'time_slice': {'start': '2020-01-01T00', 'end': '2020-01-01T11'},
          'batch_count': 2,
      },
      'evals': [{
          'name': 'eval',
          'cadence': 1,
          'rollout': '2h',
          'target_interval': '1h',
          'time_slice': {'start': '2020-01-01T00', 'end': '2020-01-01T11'},
          'batch_size': 4,
          'metrics': {
              'era5:pressure': {
                  'variables': ['temperature'],
                  'levels': [500],
                  'lead_times_in_hours': [1, 2],
              }
          },
      }],
      'wandb': {'project': 'test'},
      'log_every': 1,
      'checkpoint_every': 1,
  }
  path = os.path.join(root, 'config.yaml')
  with open(path, 'w') as f:
    yaml.safe_dump(config, f)
  return path


class TrainTest(absltest.TestCase):

  def test_keeps_checkpoints_every_keep_checkpoint_every(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = yaml.safe_load(f)
    config |= {
        'stages': [{'steps': 4, 'rollout': '2h'}],
        'evals': [],
        'wandb': None,
        'keep_checkpoint_every': 2,
    }
    config = train.TrainConfig.from_dict(config)
    config.build().run()
    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    # The two latest checkpoints, and those every 2 steps.
    self.assertCountEqual(os.listdir(checkpoints), ['2', '3', '4'])

  @pytest.mark.slow
  def test_trains_and_resumes(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    run = config.build()
    calls = []

    def recorded(name, fn):
      def wrapped():
        calls.append(name)
        return fn()

      return wrapped

    # Evaluations capture the normalization statistics when they are built,
    # so they must be built after calibration sets them.
    run = dataclasses.replace(
        run,
        calibrate=recorded('calibrate', run.calibrate),
        evaluations=recorded('evaluations', run.evaluations),
    )
    with mock.patch.object(train.wandb, 'init') as wandb_init:
      trained = run.run()
    with self.subTest('builds_evaluations_after_calibration'):
      self.assertEqual(calls, ['calibrate', 'evaluations'])
    params = jax.tree.leaves(trained.params)
    self.assertTrue(all(np.isfinite(x).all() for x in params))
    # The moving average starts at the initial parameters and lags them, so
    # it differs from the parameters only if training changed them.
    ema = jax.tree.leaves(trained.ema_params)
    self.assertTrue(any((x != y).any() for x, y in zip(params, ema)))
    counters = nnx.state(run.model, normalizations.StreamingCounter)
    self.assertNotEmpty(jax.tree.leaves(counters))
    self.assertTrue(all((c > 0).all() for c in jax.tree.leaves(counters)))
    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])
    with self.subTest('saves_metrics'):
      metrics_dir = os.path.join(config.experiment_dir, 'metrics')
      self.assertCountEqual(
          os.listdir(metrics_dir),
          [
              'metrics_000000.json',
              'metrics_000001.json',
              'metrics_000002.json',
          ],
      )
      with open(os.path.join(metrics_dir, 'metrics_000001.json')) as f:
        self.assertGreater(json.load(f)['seconds_per_train_step'], 0)
      with open(os.path.join(metrics_dir, 'metrics_000002.json')) as f:
        metrics = json.load(f)
      keys = [
          f'eval.era5:pressure.{metric}_P500_{hours}h/temperature'
          for metric in ('rmse', 'crps')
          for hours in (1, 2)
      ] + ['loss.total']
      for split in ('train', 'eval', 'eval_ema'):
        for key in keys:
          self.assertIn(key, metrics[split])
          self.assertTrue(np.isfinite(metrics[split][key]), (split, key))
    with self.subTest('logs_to_wandb'):
      wandb_init.assert_called_once()
      run_id = wandb_init.call_args.kwargs['id']
      self.assertEqual(wandb_init.call_args.kwargs['resume'], 'allow')
      logged = [c.args[0] for c in wandb_init.return_value.log.call_args_list]
      # The evaluation before the first step is logged before any loss.
      self.assertIn('eval/loss.total', logged[0])
      self.assertTrue(any('loss' in values for values in logged))
      self.assertEqual(
          logged[-1]['eval/loss.total'], metrics['eval']['loss.total']
      )

    def resume():
      # A resumed run restores the statistics rather than collecting them.
      resumed_run = config.build()
      with (
          mock.patch.object(
              train.CalibrationConfig, 'calibrate', side_effect=AssertionError
          ),
          mock.patch.object(train.wandb, 'init') as resumed_init,
      ):
        resumed = resumed_run.run()
      # The resumed run logs to the same wandb run.
      self.assertEqual(resumed_init.call_args.kwargs['id'], run_id)
      jax.tree.map(np.testing.assert_array_equal, resumed, trained)
      jax.tree.map(
          np.testing.assert_array_equal,
          resumed_run.statistics(),
          run.statistics(),
      )

    with self.subTest('resumes_without_training'):
      resume()
    with self.subTest('resumes_at_a_stage'):
      # A run stopped after the first stage continues to the same state.
      shutil.rmtree(os.path.join(checkpoints, '2'))
      resume()
      self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])

  def test_model_with_normalization_needs_calibration(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    config = dataclasses.replace(config, calibration=None, wandb=None)
    with self.assertRaisesRegex(ValueError, 'calibration'):
      config.run()


class ConfigTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    with open(_write_config(self.create_tempdir().full_path)) as f:
      self.config = yaml.safe_load(f)

  def _assert_raises(self, regex, **changes):
    config = self.config | changes
    with self.assertRaisesRegex(ValueError, regex):
      train.TrainConfig.from_dict(config)

  def test_valid_config(self):
    train.TrainConfig.from_dict(self.config)

  def test_invalid_training_raises(self):
    self._assert_raises('at least one stage', stages=[])
    self._assert_raises('ensemble_size', ensemble_size=1)
    self._assert_raises('log_every', log_every=0)
    self._assert_raises('checkpoint_every', checkpoint_every=0)
    self._assert_raises(
        'keep_checkpoint_every', checkpoint_every=2, keep_checkpoint_every=3
    )
    self._assert_raises('keep_checkpoint_every', keep_checkpoint_every=0)
    calibration = dict(self.config['calibration'], batch_count=0)
    self._assert_raises('batch_count', calibration=calibration)

  def test_invalid_time_slice_raises(self):
    for name in ('start', 'end'):
      with self.subTest(name=name):
        time_slice = {'start': '2020', 'end': '2021'} | {name: 'soon'}
        data = dict(self.config['data'], time_slice=time_slice)
        self._assert_raises(f'{name} must be a time', data=data)

  def test_targets_without_dataset_raise(self):
    data = dict(self.config['data'], datasets={})
    self._assert_raises('no dataset', data=data)

  def test_eval_metrics_without_dataset_raise(self):
    evals = copy.deepcopy(self.config['evals'])
    evals[0]['metrics']['era5:surface'] = evals[0]['metrics'].pop(
        'era5:pressure'
    )
    data = dict(self.config['data'])
    data['datasets'] = dict(data['datasets'])
    data['datasets'].pop('era5:surface', None)
    self._assert_raises(
        r"Metrics \['era5:surface'\] of evaluation eval", evals=evals, data=data
    )

  def test_invalid_stages_raise(self):
    for stage, regex in [
        ({'steps': 0, 'rollout': '2h'}, 'at least one step'),
        ({'steps': 1, 'rollout': '3h', 'target_interval': '2h'}, 'multiple'),
        ({'steps': 1, 'rollout': '2h', 'target_interval': '0h'}, 'positive'),
        (
            {'steps': 1, 'rollout': '2h', 'pushforward': '-2h'},
            'pushforward -2h is not a non-negative multiple',
        ),
        (
            {
                'steps': 1,
                'rollout': '1h',
                'target_interval': '30min',
                'pushforward': '30min',
            },
            'not a multiple of the model timestep',
        ),
        (
            {'steps': 2, 'rollout': '2h', 'pushforward_ramp_steps': 1},
            'needs a pushforward',
        ),
        (
            {
                'steps': 2,
                'rollout': '2h',
                'pushforward': '2h',
                'pushforward_ramp_steps': 3,
            },
            'pushforward_ramp_steps must be in',
        ),
        (
            {
                'steps': 2,
                'rollout': '2h',
                'pushforward': '2h',
                'pushforward_ramp_steps': 1,
                'pushforward_ramp_levels': 0,
            },
            'pushforward_ramp_levels',
        ),
        (
            {
                'steps': 2,
                'rollout': '2h',
                'pushforward': '2h',
                'pushforward_probability': 0.0,
            },
            'pushforward_probability',
        ),
    ]:
      with self.subTest(stage=stage):
        self._assert_raises(regex, stages=[stage])

  def test_invalid_init_from_raises(self):
    self._assert_raises(
        'step must be positive', init_from={'checkpoint_dir': 'x', 'step': 0}
    )
    optimizer = {'max_grad_norm': -1.0}
    self._assert_raises('max_grad_norm', optimizer=optimizer)

  def test_min_level_without_levels_raises(self):
    model_data = demo_test_utils.model_data()
    targets = train.TargetsConfig(
        variables={'temperature': 1.0},
        scales='pressure_correction',
        min_level=10.0,
    )
    with self.assertRaisesRegex(ValueError, 'no vertical levels'):
      targets.build({'temperature': _GRID}, model_data, [], [])


class PushforwardRampTest(absltest.TestCase):

  def _stage(self, pushforward, ramp_steps, levels=8, steps=1000):
    return train.StageConfig(
        steps=steps,
        rollout='24h',
        target_interval='6h',
        pushforward=pushforward,
        pushforward_ramp_steps=ramp_steps,
        pushforward_ramp_levels=levels,
    ).build()

  def _hours(self, stage, offsets):
    return [stage.pushforward_at(k) // np.timedelta64(1, 'h') for k in offsets]

  def test_without_ramp_has_full_pushforward(self):
    stage = self._stage('48h', 0)
    self.assertEqual(self._hours(stage, [0, 1, 999]), [48, 48, 48])

  def test_grows_linearly_rounded_down_to_target_interval(self):
    # 30 h has 5 target intervals, fewer than the levels, so every interval
    # is a level: 30 h times the ramp's fraction, rounded down to 6 h.
    stage = self._stage('30h', 10)
    hours = self._hours(stage, range(12))
    self.assertEqual(hours, [0, 0, 6, 6, 12, 12, 18, 18, 24, 24, 30, 30])
    expected = [6 * (k * 30 // 10 // 6) for k in range(10)]
    self.assertEqual(hours[:10], expected)

  def test_levels_cap_distinct_pushforwards(self):
    # 120 h is 20 target intervals, in 8 levels of 62 or 63 steps.
    stage = self._stage('120h', 500)
    hours = self._hours(stage, range(1000))
    self.assertEqual(sorted(set(hours[:500])), [0, 12, 30, 42, 60, 72, 90, 102])
    self.assertEqual(set(hours[500:]), {120})
    # Non-decreasing, never above the linear ramp.
    self.assertEqual(hours, sorted(hours))
    self.assertTrue(all(h <= k / 500 * 120 for k, h in enumerate(hours[:500])))
    self.assertEqual(hours[62], 0)
    self.assertEqual(hours[63], 12)
    # 48 h is 8 intervals, one per level.
    stage = self._stage('48h', 500)
    hours = self._hours(stage, range(500))
    self.assertEqual(sorted(set(hours)), list(range(0, 48, 6)))
    # A ramp of 2 steps uses 2 of the 8 levels.
    stage = self._stage('120h', 2)
    self.assertEqual(self._hours(stage, range(4)), [0, 60, 120, 120])

  def test_draws_pushforward_with_probability(self):
    stage = train.StageConfig(
        steps=1000,
        rollout='24h',
        target_interval='6h',
        pushforward='48h',
        pushforward_ramp_steps=500,
    ).build()
    self.assertEqual(stage.pushforward_probability, 0.5)

    def hours(stage, seed=0):
      return [
          stage.step_pushforward(2500 + k, k, seed) // np.timedelta64(1, 'h')
          for k in range(1000)
      ]

    drawn = hours(stage)
    ramp = self._hours(stage, range(1000))
    # Each step has the ramp's pushforward or none, the same on every call.
    self.assertTrue(all(h in (0, r) for h, r in zip(drawn, ramp)))
    self.assertEqual(drawn, hours(stage))
    self.assertNotEqual(drawn, hours(stage, seed=1))
    with_pushforward = sum(h == 48 for h in drawn[500:])
    self.assertBetween(with_pushforward, 200, 300)
    always = dataclasses.replace(stage, pushforward_probability=1.0)
    self.assertEqual(hours(always), ramp)

  def test_rollout_excludes_pushforward(self):
    self.assertEqual(self._stage('120h', 500).rollout, np.timedelta64(24, 'h'))


def _trained_names(config: train.TrainableParametersConfig, model) -> set[str]:
  """Returns the names of the parameters of `model` that `config` trains."""
  selected = nnx.state(model, nnx.All(nnx.Param, config.build(model)))
  return {training.variable_name(p) for p, _ in nnx.to_flat_state(selected)}


class TrainableParametersTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Building the model takes seconds, and no test changes it.
    cls.model = training_test_utils.tiny_model()
    cls.names = set(training.parameter_names(cls.model))

  def test_old_config_trains_all_parameters(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = yaml.safe_load(f)
    self.assertNotIn('trainable_parameters', config)
    self.assertIsNone(train.TrainConfig.from_dict(config).trainable_parameters)

  def test_parses(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = yaml.safe_load(f)
    config['trainable_parameters'] = {'include': ['operators/*']}
    parsed = train.TrainConfig.from_dict(config).trainable_parameters
    self.assertEqual(
        parsed, train.TrainableParametersConfig(include=['operators/*'])
    )

  def test_selects_included_but_not_excluded(self):
    operators = {n for n in self.names if n.startswith('operators/')}
    encoders = {n for n in self.names if n.endswith('/encode/kernel')}
    self.assertNotEmpty(operators & encoders)
    for config, expected in [
        (train.TrainableParametersConfig(), self.names),
        (train.TrainableParametersConfig(include=['operators/*']), operators),
        (
            train.TrainableParametersConfig(exclude=['*/encode/kernel']),
            self.names - encoders,
        ),
        (
            train.TrainableParametersConfig(
                include=['operators/*'], exclude=['*/encode/kernel']
            ),
            operators - encoders,
        ),
        (
            train.TrainableParametersConfig(
                include=['operators/*', '*/encode/kernel']
            ),
            operators | encoders,
        ),
    ]:
      with self.subTest(config=config):
        self.assertEqual(_trained_names(config, self.model), expected)

  def test_patterns_match_whole_names(self):
    # 'operators' alone is a prefix of names, not a name.
    with self.assertRaisesRegex(ValueError, "'operators' matches no parameter"):
      train.TrainableParametersConfig(include=['operators']).build(self.model)

  def test_unmatched_patterns_raise(self):
    for config, regex in [
        ({'include': ['nothing/*']}, "'nothing/\\*' matches no parameter\\."),
        (
            {'include': ['operators/*'], 'exclude': ['physics_step/*']},
            "'physics_step/\\*' matches no parameter that include matches",
        ),
        (
            {'include': ['operators/*'], 'exclude': ['*']},
            r"exclude \['\*'\] freezes every parameter that include"
            r" \['operators/\*'\] matches",
        ),
    ]:
      with self.subTest(config=config):
        built = train.TrainableParametersConfig(**config)
        with self.assertRaisesRegex(ValueError, regex):
          built.build(self.model)

  def test_invalid_patterns_raise(self):
    for config, regex in [
        ({'include': []}, 'include needs at least one pattern'),
        ({'include': ['']}, 'Patterns of include must not be empty'),
        ({'exclude': ['']}, 'Patterns of exclude must not be empty'),
        ({'include': ['a', 'a']}, 'Patterns of include must be unique'),
    ]:
      with self.subTest(config=config):
        with self.assertRaisesRegex(ValueError, regex):
          train.TrainableParametersConfig(**config)

  def test_trainer_without_trainable_parameters_raises(self):
    trainer = training.Trainer(
        optimizer=optax.sgd(1.0),
        loss=None,  # pyrefly: ignore[bad-argument-type]
        queries_spec={},
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=1,
        trainable_parameters=nnx.filterlib.PathIn(),
    )
    with self.assertRaisesRegex(
        ValueError, 'matches no parameter of the model'
    ):
      trainer.init(self.model)


class CheckTrainableParametersTest(absltest.TestCase):

  def _custom_metadata(self, trainable_names):
    """Returns the custom metadata orbax reads back from a checkpoint."""
    with ocp.CheckpointManager(self.create_tempdir().full_path) as checkpoints:
      metadata = None
      if trainable_names is not None:
        metadata = {'trainable_parameters': trainable_names}
      checkpoints.save(
          1,
          args=ocp.args.StandardSave([np.zeros(2)]),
          custom_metadata=metadata,
      )
      checkpoints.wait_until_finished()
      return checkpoints.metadata(1).custom_metadata

  def test_same_parameters_pass(self):
    metadata = self._custom_metadata(['a', 'b'])
    train.check_trainable_parameters(metadata, ['a', 'b'], ['a', 'b', 'c'])

  def test_other_parameters_raise(self):
    metadata = self._custom_metadata(['a', 'b'])
    with self.assertRaisesRegex(
        ValueError,
        r"only by the checkpoint: \['b'\]; only by this run: \['c'\]\. To"
        ' train other parameters, start a new experiment directory',
    ):
      train.check_trainable_parameters(metadata, ['a', 'c'], ['a', 'b', 'c'])

  def test_checkpoint_without_names_trained_all_parameters(self):
    # Checkpoints from before parameters could be frozen have no names.
    metadata = self._custom_metadata(None)
    train.check_trainable_parameters(metadata, ['a', 'b'], ['a', 'b'])
    with self.assertRaisesRegex(ValueError, 'other parameters'):
      train.check_trainable_parameters(metadata, ['a'], ['a', 'b'])


class FrozenTrainingTest(absltest.TestCase):

  @pytest.mark.slow
  def test_trains_only_included_parameters_and_resumes(self):
    root = self.create_tempdir().full_path
    with open(_write_config(root)) as f:
      config_dict = yaml.safe_load(f)
    # Evaluations and logging are not needed here.
    for key in ('evals', 'wandb'):
      del config_dict[key]
    config_dict['trainable_parameters'] = {
        'include': ['operators/*'],
        'exclude': ['*/encode/*'],
    }
    config = train.TrainConfig.from_dict(config_dict)
    run = config.build()
    initial = {
        training.variable_name(p): np.asarray(v.get_value())
        for p, v in nnx.to_flat_state(nnx.state(run.model, nnx.Param))
    }
    trained = run.run()
    for name, state in [
        ('params', trained.params),
        ('ema', trained.ema_params),
    ]:
      values = {
          training.variable_name(p): np.asarray(v.get_value())
          for p, v in nnx.to_flat_state(state)
      }
      self.assertEqual(values.keys(), initial.keys())
      changed = {k for k in values if not np.array_equal(values[k], initial[k])}
      trainable = {
          k
          for k in initial
          if k.startswith('operators/') and '/encode/' not in k
      }
      with self.subTest(name):
        # Frozen parameters are bitwise their initial values. Not every
        # trainable parameter need have a nonzero gradient, so this checks
        # only that training changed some of them; the parity tests in
        # training_test.py check the trainable updates themselves.
        self.assertLessEqual(changed, trainable)
        self.assertNotEmpty(changed)

    with self.subTest('resumes_with_the_same_parameters'):
      resumed = config.build().run()
      jax.tree.map(np.testing.assert_array_equal, resumed, trained)
    with self.subTest('refuses_to_resume_with_other_parameters'):
      other = dataclasses.replace(
          config,
          trainable_parameters=train.TrainableParametersConfig(
              include=['operators/*']
          ),
      )
      with self.assertRaisesRegex(ValueError, 'trained other parameters'):
        other.build().run()


class ApplyOverridesTest(absltest.TestCase):

  def test_sets_entries(self):
    config = {'experiment_dir': 'a', 'stages': [{'steps': 1}, {'steps': 2}]}
    overridden = train.apply_overrides(
        config,
        ['experiment_dir=/results', 'stages.1.steps=100', 'seed=3'],
    )
    self.assertEqual(
        overridden,
        {
            'experiment_dir': '/results',
            'stages': [{'steps': 1}, {'steps': 100}],
            'seed': 3,
        },
    )
    self.assertEqual(config['stages'][1], {'steps': 2})

  def test_parses_values_as_yaml(self):
    overridden = train.apply_overrides(
        {'data': {}}, ['data.time_slice=[2020, "2021"]', 'data.seed=null']
    )
    self.assertEqual(
        overridden, {'data': {'time_slice': [2020, '2021'], 'seed': None}}
    )

  def test_raises_without_value(self):
    with self.assertRaisesRegex(ValueError, 'KEY=VALUE'):
      train.apply_overrides({}, ['seed'])

  def test_raises_for_missing_parent(self):
    with self.assertRaises(KeyError):
      train.apply_overrides({}, ['data.seed=1'])


class DemoConfigTest(absltest.TestCase):

  def test_parses(self):
    config = train.TrainConfig.from_dict(DEMO_TRAINING)
    self.assertEqual(config.checkpoint_every, 500)

  def test_parses_sweep_overrides(self):
    # The overrides of an arm of a sweep of Muon with pushforwards.
    overrides = (
        [
            'experiment_dir=gs://bucket/runs/plus-muon5e-4-pf120h-pfmix',
            (
                'wandb={entity: ai2cm, project: ngcm-plus, name:'
                ' plus-muon5e-4-pf120h-pfmix}'
            ),
            'optimizer.type=muon',
            'optimizer.learning_rate=5.0e-4',
            'optimizer.muon_learning_rate=5.0e-4',
            'optimizer.max_grad_norm=150.0',
            'optimizer.skip_non_finite=true',
            'keep_checkpoint_every=2500',
            (
                'init_from={checkpoint_dir:'
                ' gs://bucket/runs/plus-muon5e-4-pf0/checkpoints, step: 2500}'
            ),
            (
                'free_run_evals=[{name: free_run, cadence: 2500, members: 6,'
                " start: '2020-01-01T00', duration: 366d}]"
            ),
        ]
        + [f'stages.{i}.pushforward=120h' for i in (1, 2, 3)]
        + [f'stages.{i}.pushforward_probability=0.5' for i in (1, 2, 3)]
        + ['stages.1.pushforward_ramp_steps=500']
    )
    config = train.TrainConfig.from_dict(
        train.apply_overrides(DEMO_TRAINING, overrides)
    )
    self.assertEqual(config.optimizer.type, 'muon')
    self.assertEqual(config.optimizer.max_grad_norm, 150.0)
    self.assertTrue(config.optimizer.skip_non_finite)
    assert config.init_from is not None
    self.assertEqual(config.init_from.step, 2500)
    stages = [stage.build() for stage in config.stages]
    self.assertEqual([s.ramp_steps for s in stages], [0, 500, 0, 0])
    self.assertEqual(
        [s.pushforward_probability for s in stages], [0.5, 0.5, 0.5, 0.5]
    )
    self.assertEqual(
        [s.pushforward // np.timedelta64(1, 'h') for s in stages],
        [0, 120, 120, 120],
    )
    # Data of 72 h rollouts after 120 h, every 6 h.
    self.assertEqual(stages[3].timedelta.deltas[-1], np.timedelta64(192, 'h'))
    # A year of 6-hourly outputs from 2020, scoring every kept checkpoint.
    (free_run,) = config.free_run_evals
    self.assertEqual(free_run.cadence, config.keep_checkpoint_every)
    schedule = free_run.schedule()
    self.assertEqual(schedule.start, np.datetime64('2020-01-01T00'))
    self.assertEqual(schedule.outputs, 366 * 4)
    self.assertEqual(free_run.members, 6)


class DemoParityTest(absltest.TestCase):
  """`DEMO_TRAINING` builds the training of the demo configuration."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.demo = _demo_trainer_kwargs()

  def test_loss(self):
    loss_config = _parse(train.LossConfig, 'loss')
    coords = {
        key: {v: _DEMO_COORDS[key] for v in names}
        for key, names in _DEMO_TARGETS.items()
    }
    loss = loss_config.build(coords, demo_test_utils.model_data())
    process = loss_config.process_observations()
    demo_loss = self.demo['train_schedule'].stages[0].loss
    demo_process = self.demo['process_observations']

    rng = np.random.default_rng(0)
    # The demo's processing shards batches over devices.
    batch = cx.SizedAxis('batch', jax.device_count())
    ensemble = cx.SizedAxis('ensemble', 2)

    # Values of about the inverse of their loss scale, so that every
    # variable contributes to the loss.
    magnitudes = {
        v: 1 / np.mean(scales[1]) if isinstance(scales, tuple) else 1 / scales
        for v, scales in (
            demo._PRESSURE_LOSS_NORM_PROFILES
            | demo._SURFACE_LOSS_NORM_SCALES
            | demo._PRECIP_LOSS_NORM_SCALES
        ).items()
    }

    def sample(*axes):
      return {
          key: {
              v: cx.field(
                  magnitudes[v]
                  * rng.normal(size=cx.coords.compose(*axes, c).shape),
                  *axes,
                  c,
              )
              for v, c in variables.items()
          }
          for key, variables in coords.items()
      }

    predictions = sample(ensemble, batch)
    targets = sample(batch)
    # Precipitation is missing at some times, which both losses skip.
    precip = np.array(targets['era5:precip']['total_precipitation_6hr'].data)
    precip[:, :5] = np.nan
    targets['era5:precip']['total_precipitation_6hr'] = cx.field(
        precip, batch, _GRID
    )
    times = coordinates.TimeDelta(
        np.arange(1, 5) * np.timedelta64(6, 'h')
    ).fields['timedelta']
    context = {'times': times, 'timedelta': times.isel({'timedelta': 1})}

    def total(loss, process):
      evaluator = loss.with_context(context)
      agg = evaluator.evaluate(process(predictions), process(targets))
      return float(evaluator.evaluate_total({}, {}, agg).data)

    expected = total(demo_loss, demo_process)
    self.assertTrue(np.isfinite(expected))
    # Both compute the same operations in the same order, and their totals
    # were measured to be equal.
    np.testing.assert_allclose(total(loss, process), expected, rtol=1e-6)

  def test_optimizer(self):
    optimizer = _parse(train.OptimizerConfig, 'optimizer').build()
    demo_optimizer = self.demo['optimization_config'].optimizer
    params = {'w': jnp.linspace(-1.0, 1.0, 5)}
    grads = {'w': jnp.linspace(0.5, -2.0, 5)}
    state = optimizer.init(params)
    self.assertEqual(
        jax.tree.structure(state),
        jax.tree.structure(demo_optimizer.init(params)),
    )
    for step in [0, 15_000, 25_000]:
      with self.subTest(step=step):
        at_step = jax.tree.map(
            lambda x, s=step: jnp.full_like(x, s)
            if jnp.issubdtype(x.dtype, jnp.integer)
            else x,
            state,
        )
        updates, _ = optimizer.update(grads, at_step, params)
        expected, _ = demo_optimizer.update(grads, at_step, params)
        np.testing.assert_array_equal(
            jax.tree.leaves(updates), jax.tree.leaves(expected)
        )
    self.assertEqual(
        DEMO_TRAINING['ema_num_steps'],
        self.demo['optimization_config'].ema_num_steps,
    )
    self.assertEqual(
        DEMO_TRAINING['ensemble_size'], self.demo['ensemble_axis'].size
    )

  def test_trains_all_parameters(self):
    # The demo leaves terrax's filter of trainable parameters at its default,
    # all parameters, as leaving `trainable_parameters` unset does.
    self.assertNotIn('trainable_parameters_filter', self.demo)
    self.assertIsNone(
        train.TrainConfig.from_dict(DEMO_TRAINING).trainable_parameters
    )

  def test_stages(self):
    data = _parse(train.DataConfig, 'data')
    stages = _parse_list(train.StageConfig, 'stages')
    model = demo_test_utils.model_config().build(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    variables = {k: list(v) for k, v in _DEMO_TARGETS.items()}
    datasets = {
        key: _dataset(names, _DEMO_COORDS[key])
        for key, names in variables.items()
    }
    datasets['era5:ocean_surface'] = _dataset(
        demo.OCEAN_VARS + demo.ICE_VARS, _GRID
    )
    demo_stages = self.demo['train_schedule'].stages
    self.assertLen(stages, len(demo_stages))
    for i, (stage, demo_stage) in enumerate(zip(stages, demo_stages)):
      with self.subTest(stage=i):
        inputs_spec, forcings_spec = train.rollout_specs(
            stage.build().timedelta,
            model.inputs_spec,
            model.forcings_spec,
            variables,
            datasets,
        )
        self.assertEqual(inputs_spec, _canonical(demo_stage.inputs_spec))
        self.assertEqual(
            forcings_spec, _canonical(demo_stage.dynamic_inputs_spec)
        )
        self.assertEqual(stage.steps, demo_stage.duration)
        self.assertEqual(
            timesteps.parse_timedelta(data.time_sample_offset),
            demo_stage.time_sample_offset,
        )
        self.assertEqual(
            train.batch_size_per_device(data.batch_size, _demo_mesh()),
            demo_stage.batch_size_per_device,
        )
        self.assertEqual(
            data.shuffle_buffer_size, demo_stage.shuffle_buffer_size
        )
        assert data.time_slice is not None
        self.assertEqual(
            data.time_slice.as_tuple(), demo_stage.train_time_slice
        )

  def test_parallelism(self):
    # The demo shards ensembles over 2 devices by default, as train.py does on
    # an even number of devices such as the test's 8. The demo's mesh above
    # has one ensemble shard, so that it fits on any number of devices.
    mesh = _demo_mesh()
    assert mesh.spmd_mesh is not None
    demo_shards = (
        inspect.signature(demo.get_config).parameters['ensemble_shards'].default
    )
    self.assertEqual(mesh.spmd_mesh.shape['ensemble'], demo_shards)
    demo_mesh = self.demo['data_loader'].parallelism_mesh
    self.assertEqual(mesh.field_partitions, demo_mesh.field_partitions)

  def test_eval(self):
    (eval_config,) = _parse_list(train.EvalConfig, 'evals')
    data = _parse(train.DataConfig, 'data')
    (demo_eval,) = self.demo['eval_schedule'].stages
    model = demo_test_utils.model_config().build(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    variables = {k: m.variables for k, m in eval_config.metrics.items()}
    datasets = {
        key: _dataset(_DEMO_TARGETS[key], _DEMO_COORDS[key])
        for key in _DEMO_TARGETS
    }
    datasets['era5:ocean_surface'] = _dataset(
        demo.OCEAN_VARS + demo.ICE_VARS, _GRID
    )
    inputs_spec, forcings_spec = train.rollout_specs(
        eval_config.timedelta(),
        model.inputs_spec,
        model.forcings_spec,
        variables,
        datasets,
    )
    self.assertEqual(inputs_spec, _canonical(demo_eval.inputs_spec))
    self.assertEqual(forcings_spec, _canonical(demo_eval.dynamic_inputs_spec))
    self.assertEqual(
        {
            k: {v: _DEMO_COORDS[k] for v in names}
            for k, names in variables.items()
        },
        demo_eval.queries_spec,
    )
    self.assertEqual(eval_config.name, demo_eval.name)
    self.assertEqual(eval_config.cadence, demo_eval.cadence)
    self.assertEqual(eval_config.batches, demo_eval.num_batches)
    self.assertEqual(
        train.batch_size_per_device(eval_config.batch_size, _demo_mesh()),
        demo_eval.batch_size_per_device,
    )
    assert eval_config.time_slice is not None
    self.assertEqual(
        eval_config.time_slice.as_tuple(), demo_eval.eval_time_slice
    )
    assert data.time_slice is not None
    self.assertEqual(data.time_slice.as_tuple(), demo_eval.train_time_slice)
    self.assertEqual(
        train.timesteps_lib.parse_timedelta(data.time_sample_offset),
        demo_eval.time_sample_offset,
    )

    # The metrics of random predictions, at the lead times of the metrics and
    # one other.
    rng = np.random.default_rng(0)
    ensemble = cx.SizedAxis('ensemble', 2)
    batch = cx.SizedAxis('batch', 1)
    timedelta = coordinates.TimeDelta(
        np.array([6, 12, 24, 48, 72, 168]) * np.timedelta64(1, 'h')
    )
    coord = _DEMO_COORDS['era5:pressure']

    def sample(*axes):
      return {
          'era5:pressure': {
              v: cx.field(
                  rng.normal(size=cx.coords.compose(*axes, coord).shape),
                  *axes,
                  coord,
              )
              for v in variables['era5:pressure']
          }
      }

    predictions = sample(ensemble, batch, timedelta)
    targets = sample(batch, timedelta)

    def values(evaluator):
      agg = evaluator.evaluate(predictions, targets)
      return metrics_lib.metric_values('eval', evaluator, agg)

    expected = values(demo_eval.metrics_evaluator)
    actual = values(eval_config.build())
    self.assertLen(expected, 2 * 3 * 5 * len(variables['era5:pressure']))
    self.assertEqual(actual.keys(), expected.keys())
    for key, value in expected.items():
      self.assertTrue(np.isfinite(value), key)
      # Both compute the same operations in the same order.
      self.assertEqual(actual[key], value, key)


class DemoCalibrationTest(absltest.TestCase):
  """`DEMO_TRAINING` collects the statistics the demo configuration does."""

  @pytest.mark.slow
  def test_matches_demo_calibrator(self):
    with demo_test_utils.small_grid_patches():
      kwargs = _demo_trainer_kwargs()
    [demo_calibrator] = [
        c
        for c in kwargs['calibration_modules']
        if isinstance(c, model_calibrators.CollectNormalizationStats)
    ]
    calibration = _parse(train.CalibrationConfig, 'calibration')
    start, end = calibration.time_slice.as_tuple()
    self.assertEqual(
        demo_calibrator,
        model_calibrators.CollectNormalizationStats(
            train_stage_idx=0,
            rng_seed=calibration.seed,
            time_start=start,
            time_end=end,
            batch_count=calibration.batch_count,
        ),
    )
    # One sample tests the collection, while the demo's calibrator, which
    # retraces the model for each sample, takes about 50 s per sample and model.
    demo_calibrator = dataclasses.replace(
        demo_calibrator, time_end='2005-01-02', batch_count=1
    )
    calibration = dataclasses.replace(
        calibration,
        time_slice=train.TimeSlice('2005-01-01', '2005-01-02'),
        batch_count=1,
    )
    schedule = kwargs['train_schedule']
    datasets = _calibration_datasets(schedule.stages[0], days=2)
    loader = data_loading.DataLoader(datasets)

    reference = demo_test_utils.calibrated_reference_model(
        random_statistics=False
    )
    model = demo_test_utils.plus_model(reference)
    # The demo model derives the keys of its random processes from a key
    # differently from `Model.initial_state`.
    with mock.patch.object(
        type(reference),
        'initialize_random_processes',
        demo_test_utils.init_reference_random_processes,
    ):
      demo_calibrator(reference, loader, schedule)

    data = _parse(train.DataConfig, 'data')
    stage = _parse_list(train.StageConfig, 'stages')[0].build()
    calibration.calibrate(
        model,
        loader,
        datasets,
        {k: list(v) for k, v in _DEMO_TARGETS.items()},
        stage.timedelta,
        timesteps.parse_timedelta(data.time_sample_offset),
    )

    expected = dict(
        nnx.to_flat_state(
            nnx.state(
                demo_test_utils.plus_model(reference),
                nnx_adapter.NORMALIZATION_STATISTICS,
            )
        )
    )
    actual = dict(
        nnx.to_flat_state(
            nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)
        )
    )
    self.assertEqual(set(actual), set(expected))
    for path, variable in actual.items():
      for k, field in variable.get_value().items():
        expected_field = expected[path].get_value()[k]
        np.testing.assert_array_equal(
            field.data, expected_field.data, err_msg=f'{path} {k}'
        )
        if isinstance(variable, normalizations.StreamingCounter):
          self.assertTrue((expected_field.data > 0).all(), msg=f'{path} {k}')


class ParallelismTest(absltest.TestCase):

  def test_shards_ensembles_over_devices_they_divide(self):
    # The test's 8 devices.
    cases = {
        (2, 1): {'batch': 4, 'ensemble': 2, 'z': 1, 'x': 1, 'y': 1},
        (3, 1): {'batch': 8, 'ensemble': 1, 'z': 1, 'x': 1, 'y': 1},
        (4, 2): {'batch': 1, 'ensemble': 4, 'z': 1, 'x': 2, 'y': 1},
    }
    for (ensemble_size, x_shards), shape in cases.items():
      with self.subTest(ensemble_size=ensemble_size, x_shards=x_shards):
        mesh = train.Parallelism(x_shards=x_shards).build(ensemble_size)
        assert mesh.spmd_mesh is not None
        self.assertEqual(dict(mesh.spmd_mesh.shape), shape)
        self.assertEqual(
            mesh.field_partitions['horizontal'],
            {'batch': 'batch', 'ensemble': 'ensemble'},
        )

  def test_too_many_spatial_shards_raises(self):
    with self.assertRaisesRegex(ValueError, 'cannot be divided'):
      train.Parallelism(x_shards=3).build(2)

  def test_invalid_options_raise(self):
    cases: dict[str, dict[str, Any]] = {
        'positive': dict(z_shards=0),
        'needs schemas': dict(field_partitions={'horizontal': {}}),
        'cannot partition': dict(
            field_partitions={'horizontal': {'batch': 'x'}, 'vertical': {}}
        ),
        'not a z, x or y': dict(
            field_partitions={
                'horizontal': {'longitude': 'w'},
                'vertical': {},
            }
        ),
    }
    for message, kwargs in cases.items():
      with self.subTest(message):
        with self.assertRaisesRegex(ValueError, message):
          train.Parallelism(**kwargs)

  def test_flags_set_rematerialization(self):
    with self.subTest('default'):
      self.assertEqual(train.parallelism_from_flags(), train.Parallelism())
    # Flag values as parsed from e.g. `--remat process,step`.
    cases = {
        ('all',): training.RematConfig('remat', 'remat', 'remat'),
        ('step',): training.RematConfig(step_policy='remat'),
        ('process', 'step'): training.RematConfig(
            step_policy='remat', process_policy='remat'
        ),
    }
    for parts, expected in cases.items():
      with self.subTest(parts), flagsaver.flagsaver(remat=list(parts)):
        self.assertEqual(train.parallelism_from_flags().remat, expected)
    with self.assertRaisesRegex(flags.IllegalFlagValueError, 'must be "all"'):
      with flagsaver.flagsaver(remat=['recompute']):
        pass

  def test_batch_size_per_device(self):
    mesh = train.Parallelism().build(2)
    self.assertEqual(train.batch_size_per_device(8, mesh), 2)
    with self.assertRaisesRegex(ValueError, 'not a multiple'):
      train.batch_size_per_device(6, mesh)

  def test_batch_size_must_divide_over_devices(self):
    with open(_write_config(self.create_tempdir().full_path)) as f:
      config = yaml.safe_load(f)
    config['data']['batch_size'] = 6
    with self.assertRaisesRegex(ValueError, 'not a multiple'):
      train.TrainConfig.from_dict(config).build()


class EvalConfigTest(absltest.TestCase):

  def _config(self, **overrides):
    kwargs: dict[str, Any] = dict(
        name='eval',
        cadence=10,
        rollout='24h',
        target_interval='6h',
        time_slice=train.TimeSlice('2024', '2025'),
        metrics={
            'era5:pressure': train.EvalMetricsConfig(
                variables=['temperature'],
                levels=[500],
                lead_times_in_hours=[12, 24],
            )
        },
    )
    return train.EvalConfig(**(kwargs | overrides))

  def test_timedelta(self):
    np.testing.assert_array_equal(
        self._config().timedelta().deltas,
        np.arange(0, 30, 6) * np.timedelta64(1, 'h'),
    )

  def test_invalid_configs_raise(self):
    def leads(*hours):
      return {
          'era5:pressure': train.EvalMetricsConfig(
              variables=['temperature'],
              levels=[500],
              lead_times_in_hours=list(hours),
          )
      }

    cases = {
        'is the loss evaluation': dict(name='loss'),
        'must be positive': dict(batches=0),
        'at least one dataset': dict(metrics={}),
        r'\[48\] of era5:pressure are not target times': dict(
            metrics=leads(12, 48)
        ),
        r'\[9\] of era5:pressure are not target times': dict(metrics=leads(9)),
        r'\[0\] of era5:pressure are not target times': dict(metrics=leads(0)),
    }
    for message, overrides in cases.items():
      with self.subTest(message):
        with self.assertRaisesRegex(ValueError, message):
          self._config(**overrides)

  def test_invalid_metrics_raise(self):
    with self.assertRaisesRegex(ValueError, 'rmse or crps'):
      train.EvalMetricsConfig(
          variables=['t'],
          levels=[500],
          lead_times_in_hours=[6],
          # An invalid metric, which its Literal annotation excludes.
          metrics=['mae'],  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(ValueError, 'levels must not be empty'):
      train.EvalMetricsConfig(
          variables=['t'], levels=[], lead_times_in_hours=[6]
      )

  def test_names_must_be_unique(self):
    config = dict(DEMO_TRAINING)
    config['evals'] = DEMO_TRAINING['evals'] * 2
    with self.assertRaisesRegex(ValueError, 'unique names'):
      train.TrainConfig.from_dict(config)


if __name__ == '__main__':
  absltest.main()
