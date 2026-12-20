"""Tests of training a model from a YAML configuration."""

import copy
import dataclasses
import functools
import inspect
import json
import os
import shutil
import signal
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
from neuralgcm.plus import checkpointing
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import export_inference_checkpoint
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import metrics as metrics_lib
from neuralgcm.plus import provenance
from neuralgcm.plus import terrax_model
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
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
      # Two stages, so that a run can resume between them.
      'stages': [{'steps': 1, 'rollout': '2h'}, {'steps': 1, 'rollout': '2h'}],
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
      'checkpoints': {'save_every': 1},
  }
  path = os.path.join(root, 'config.yaml')
  with open(path, 'w') as f:
    yaml.safe_dump(config, f)
  return path


def _train_config(test: absltest.TestCase, **changes) -> train.TrainConfig:
  """Returns the config `_write_config` writes for `test`, with `changes`."""
  with open(_write_config(test.create_tempdir().full_path)) as f:
    config = yaml.safe_load(f)
  return train.TrainConfig.from_dict(config | changes)


def _record_sigterm(test: absltest.TestCase) -> list[int]:
  """Records SIGTERM for the rest of `test` rather than ending the process.

  So a test raising SIGTERM fails, rather than killing pytest, if training
  does not handle it.
  """
  received = []
  previous = signal.signal(
      signal.SIGTERM, lambda signum, frame: received.append(signum)
  )
  test.addCleanup(signal.signal, signal.SIGTERM, previous)
  return received


def _train_checkpoint_steps(experiment_dir: str) -> list[str]:
  return os.listdir(os.path.join(experiment_dir, 'train_checkpoints'))


def _train_checkpoint(config: train.TrainConfig, step: int) -> str:
  """Returns the path of the training checkpoint of `step` of a run."""
  return os.path.join(config.experiment_dir, 'train_checkpoints', str(step))


def _inference_checkpoint_steps(experiment_dir: str) -> list[str]:
  directory = os.path.join(experiment_dir, 'inference_checkpoints')
  return os.listdir(directory) if os.path.exists(directory) else []


def _assert_holds_parameters(path: str, expected: nnx.State) -> None:
  """Asserts the inference checkpoint at `path` has parameters `expected`."""
  model = inference_checkpoint.load(path, remat='none')
  jax.tree.map(
      np.testing.assert_array_equal, nnx.state(model, nnx.Param), expected
  )


def _terminating_after_first_batch(batches: train.Batches) -> train.Batches:
  """Returns `batches` raising SIGTERM as the second batch of a stage is drawn.

  Training draws that batch at its second step, so it stops at its third.
  """

  def terminating(timedelta):
    stage_batches = batches(timedelta)
    yield next(stage_batches)
    signal.raise_signal(signal.SIGTERM)
    yield from stage_batches

  return terminating


class TrainTest(absltest.TestCase):

  @pytest.mark.slow
  def test_preserves_checkpoints_of_stages_and_every_preserve_every(self):
    config = _train_config(
        self,
        stages=[{'steps': 3, 'rollout': '2h'}, {'steps': 5, 'rollout': '2h'}],
        evals=[],
        wandb=None,
        checkpoints={
            'save_every': 2,
            'save_after_seconds': None,
            'preserve_every': 4,
        },
    )
    version = provenance.CodeVersion(commit='abc123', dirty=True)
    run = dataclasses.replace(config.build(), code_version=version)
    trained = run.run()
    # Checkpoints are saved every 2 steps and at the ends of stages, steps 3
    # and 8. Preserved are those of the ends of stages, of step 4 and the two
    # latest, of steps 6 and 8.
    self.assertCountEqual(
        _train_checkpoint_steps(config.experiment_dir), ['3', '4', '6', '8']
    )
    # Inference checkpoints are of those preserved for good, and the last step.
    self.assertCountEqual(
        _inference_checkpoint_steps(config.experiment_dir), ['3', '4', '8']
    )
    _assert_holds_parameters(
        os.path.join(config.experiment_dir, 'inference_checkpoints', '8'),
        trained.ema_params,
    )
    with self.subTest('checkpoints_record_the_code_version_and_step'):
      checkpoints = os.path.join(config.experiment_dir, 'train_checkpoints')
      with checkpointing.read_only_manager(checkpoints) as manager:
        for step in (3, 4, 6, 8):
          self.assertEqual(
              manager.metadata(step).custom_metadata,
              {'git_commit': 'abc123', 'git_dirty': True, 'step': step},
          )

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
    checkpoints = os.path.join(config.experiment_dir, 'train_checkpoints')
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
      logged = [c.args[0] for c in wandb_init.return_value.log.call_args_list]
      # The evaluation before the first step is logged before any loss.
      self.assertIn('eval/loss.total', logged[0])
      self.assertTrue(any('loss' in values for values in logged))
      self.assertEqual(
          logged[-1]['eval/loss.total'], metrics['eval']['loss.total']
      )

    def resume(resumed_config=config):
      # A resumed run restores the statistics rather than collecting them.
      resumed_run = resumed_config.build()
      with (
          mock.patch.object(
              train.CalibrationConfig, 'calibrate', side_effect=AssertionError
          ),
          mock.patch.object(train.wandb, 'init'),
      ):
        resumed = resumed_run.run()
      jax.tree.map(np.testing.assert_array_equal, resumed, trained)
      jax.tree.map(
          np.testing.assert_array_equal,
          resumed_run.statistics(),
          run.statistics(),
      )

    with self.subTest('resumes_without_training'):
      resume()
    with self.subTest('resumes_with_other_rematerialization'):
      model = dataclasses.replace(config.model, remat='atmosphere_step')
      resume(dataclasses.replace(config, model=model))
    with self.subTest('refuses_another_model'):
      model = dataclasses.replace(config.model, tracers=[])
      changed = dataclasses.replace(config, model=model)
      with (
          mock.patch.object(changed.model_data, 'load') as load,
          self.assertRaisesRegex(ValueError, r"differs .*\['tracers'\]"),
      ):
        changed.run()
      # It fails before loading anything or replacing the run's config.
      load.assert_not_called()
      self.assertFalse(
          os.path.exists(os.path.join(config.experiment_dir, 'config.yaml'))
      )
    with self.subTest('resumes_at_a_stage'):
      # A run stopped after the first stage continues to the same state.
      shutil.rmtree(os.path.join(checkpoints, '2'))
      resume()
      self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])

  @pytest.mark.slow
  def test_stops_on_sigterm_and_resumes(self):
    # No checkpoint is due by steps or by time before the end of the first
    # stage, at step 2.
    config = _train_config(
        self,
        stages=[{'steps': 2, 'rollout': '2h'}, {'steps': 1, 'rollout': '2h'}],
        wandb=None,
        checkpoints={'save_every': 100, 'save_after_seconds': None},
    )
    uninterrupted = dataclasses.replace(
        config, experiment_dir=config.experiment_dir + '_uninterrupted'
    )
    expected = uninterrupted.build().run()
    run = config.build()
    received = _record_sigterm(self)
    handler = signal.getsignal(signal.SIGTERM)
    batches = _terminating_after_first_batch(run.batches)
    with self.assertRaisesRegex(checkpointing.TrainingInterrupted, 'step 2'):
      dataclasses.replace(run, batches=batches).run()
    self.assertEmpty(received)
    self.assertIs(signal.getsignal(signal.SIGTERM), handler)
    metrics_dir = os.path.join(config.experiment_dir, 'metrics')
    self.assertEqual(_train_checkpoint_steps(config.experiment_dir), ['2'])
    # Step 2 ends a stage, but a run stopping on SIGTERM saves no inference
    # checkpoint.
    self.assertEmpty(_inference_checkpoint_steps(config.experiment_dir))
    # The run stopped before the evaluations of step 2.
    self.assertCountEqual(
        os.listdir(metrics_dir), ['metrics_000000.json', 'metrics_000001.json']
    )
    resumed = config.build().run()
    # Resuming at the end of a stage continues to the same state, and the
    # resumed run evaluates the step it stopped at.
    jax.tree.map(np.testing.assert_array_equal, resumed, expected)
    self.assertCountEqual(
        os.listdir(metrics_dir),
        os.listdir(os.path.join(uninterrupted.experiment_dir, 'metrics')),
    )
    self.assertIn('metrics_000002.json', os.listdir(metrics_dir))
    # The resumed run saves the inference checkpoint the stop did not.
    self.assertCountEqual(
        _inference_checkpoint_steps(config.experiment_dir), ['2', '3']
    )

  @pytest.mark.slow
  def test_saves_a_checkpoint_off_schedule_on_sigterm(self):
    # Step 2, at which the run stops, is not one at which the schedule saves.
    run = _train_config(
        self,
        stages=[{'steps': 4, 'rollout': '2h'}],
        evals=[],
        wandb=None,
        checkpoints={'save_every': 100, 'save_after_seconds': None},
    ).build()
    received = _record_sigterm(self)
    batches = _terminating_after_first_batch(run.batches)
    with self.assertRaisesRegex(checkpointing.TrainingInterrupted, 'step 2'):
      dataclasses.replace(run, batches=batches).run()
    self.assertEmpty(received)
    self.assertEqual(os.listdir(run.checkpoint_dir), ['2'])

  @pytest.mark.slow
  def test_resumes_from_and_exports_checkpoints_of_older_runs(self):
    # Two stages of one step, with checkpoints of steps 1 and 2.
    config = _train_config(self, evals=[], wandb=None)
    expected = config.run()
    # Step 1 as runs from before named items and train_checkpoints saved it.
    run = config.build()
    state, statistics = checkpointing.restore(
        _train_checkpoint(config, 1),
        run.trainer.init(run.model),
        run.statistics(),
    )
    old = dataclasses.replace(
        config, experiment_dir=config.experiment_dir + '_old'
    )
    old_checkpoints = os.path.join(old.experiment_dir, 'checkpoints')
    with ocp.CheckpointManager(old_checkpoints) as checkpoints:
      leaves = jax.tree.leaves((state, statistics))
      checkpoints.save(1, args=ocp.args.StandardSave(leaves))
      checkpoints.wait_until_finished()

    with self.assertLogs(level='WARNING') as logs:
      resumed = old.run()
    self.assertTrue(any('deprecated' in line for line in logs.output))
    jax.tree.map(np.testing.assert_array_equal, resumed, expected)
    # The run goes on saving training checkpoints where it found them.
    self.assertCountEqual(os.listdir(old_checkpoints), ['1', '2'])
    self.assertFalse(
        os.path.exists(os.path.join(old.experiment_dir, 'train_checkpoints'))
    )
    # It saves the inference checkpoint of step 1, which ends a stage, on
    # resuming from it.
    self.assertCountEqual(
        _inference_checkpoint_steps(old.experiment_dir), ['1', '2']
    )

    exported = self.create_tempdir().full_path
    with self.subTest('exports_a_checkpoint_of_the_flat_layout'):
      path = export_inference_checkpoint.export(
          old.experiment_dir, step=1, output=os.path.join(exported, 'old')
      )
      _assert_holds_parameters(path, state.ema_params)
    with self.subTest('exports_the_latest_checkpoint_from_the_command_line'):
      path = os.path.join(exported, 'latest')
      with flagsaver.flagsaver(output=path):
        export_inference_checkpoint.main(['export', config.experiment_dir])
      _assert_holds_parameters(path, expected.ema_params)
    with self.subTest('refuses_to_replace_a_checkpoint'):
      with self.assertRaisesRegex(ValueError, 'exists'):
        export_inference_checkpoint.export(config.experiment_dir, 2, None)

  def test_model_with_normalization_needs_calibration(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    config = dataclasses.replace(config, calibration=None, wandb=None)
    with self.assertRaisesRegex(ValueError, 'calibration'):
      config.run()


def _warm_start(
    source: train.TrainConfig, name: str, **init_from
) -> train.TrainConfig:
  """Returns `source` in experiment directory `name` beside its own.

  The run starts from a checkpoint of `source`, as `init_from` describes,
  and uses its data files.
  """
  return dataclasses.replace(
      source,
      experiment_dir=os.path.join(os.path.dirname(source.experiment_dir), name),
      init_from=train.InitFromConfig(**init_from),
  )


def _run_without_calibration(
    run: train.Training, stages: list[train.Stage] | None = None
) -> training.TrainState:
  """Returns the state `run` trains to, failing if it calibrates.

  Args:
    run: The run.
    stages: Stages run instead of those of `run`, if any; with none, the run
      returns the state it starts from.
  """
  if stages is not None:
    run = dataclasses.replace(run, stages=stages)
  with mock.patch.object(
      train.CalibrationConfig, 'calibrate', side_effect=AssertionError
  ):
    return run.run()


def _assert_equal(actual: Any, expected: Any) -> None:
  jax.tree.map(np.testing.assert_array_equal, actual, expected)


class InitFromTest(absltest.TestCase):
  """A run starting from another's checkpoint, as terrax's warm start does.

  `ReferenceInitialCheckpointTest` checks that terrax's `RolloutTrainer`
  starts from the same parts of a checkpoint, at the same step.
  """

  def _source(self, **changes) -> tuple[train.TrainConfig, train.Training]:
    """Returns a run trained for two steps, a stage each, and its config."""
    config = _train_config(self, evals=[], wandb=None, **changes)
    run = config.build()
    run.run()
    return config, run

  def _checkpoint(
      self, config: train.TrainConfig, run: train.Training, step: int
  ) -> tuple[training.TrainState, nnx.State]:
    """Returns the training state and statistics of a checkpoint of `run`."""
    return checkpointing.restore(
        _train_checkpoint(config, step),
        run.trainer.init(run.model),
        run.statistics(),
    )

  @pytest.mark.slow
  def test_continues_another_runs_training_and_then_resumes_its_own(self):
    source, source_run = self._source()
    expected, expected_statistics = self._checkpoint(source, source_run, 1)
    trained, _ = self._checkpoint(source, source_run, 2)
    # A copy of the checkpoint of step 1 in a directory of another name, as
    # of a checkpoint kept as the best.
    copy = os.path.join(os.path.dirname(source.experiment_dir), 'kept', 'best')
    shutil.copytree(_train_checkpoint(source, 1), copy)
    config = _warm_start(source, 'continued', checkpoint=copy)

    with self.subTest('starts_from_the_whole_checkpoint'):
      run = config.build()
      _assert_equal(_run_without_calibration(run, stages=[]), expected)
      _assert_equal(run.statistics(), expected_statistics)

    with self.subTest('continues_at_its_step'):
      # Step 1 starts the second stage, which ends at the source's step 2.
      run = config.build()
      _assert_equal(_run_without_calibration(run), trained)
      # The run saves its own checkpoints, after its first step.
      self.assertEqual(_train_checkpoint_steps(config.experiment_dir), ['2'])

    with self.subTest('resumes_from_its_own_checkpoints'):
      shutil.rmtree(source.experiment_dir)
      shutil.rmtree(copy)
      with self.assertLogs(level='INFO') as logs:
        run = config.build()
      self.assertTrue(any('is ignored' in line for line in logs.output))
      _assert_equal(_run_without_calibration(run), trained)

  @pytest.mark.slow
  def test_resets_the_optimizer_state(self):
    source, source_run = self._source()
    source_state, source_statistics = self._checkpoint(source, source_run, 1)
    # Another optimizer, whose state has another structure: the decay of the
    # learning rate adds a count of steps.
    optimizer = train.OptimizerConfig(
        learning_rate=1e-3,
        decay=train.LearningRateDecayConfig(
            transition_begin=0, transition_steps=10, decay_rate=0.5
        ),
    )
    config = dataclasses.replace(
        _warm_start(
            source,
            'reset',
            checkpoint=_train_checkpoint(source, 1),
            reset_optimizer_state=True,
        ),
        optimizer=optimizer,
    )

    with self.subTest('starts_from_the_moving_average'):
      run = config.build()
      initial = _run_without_calibration(run, stages=[])
      _assert_equal(initial.params, source_state.ema_params)
      _assert_equal(initial.ema_params, source_state.ema_params)
      _assert_equal(
          initial.opt_state,
          optimizer.build().init(source_state.ema_params),
      )
      _assert_equal(run.statistics(), source_statistics)

    with self.subTest('trains_from_step_0'):
      run = config.build()
      trained = _run_without_calibration(run)
      self.assertCountEqual(
          _train_checkpoint_steps(config.experiment_dir), ['1', '2']
      )

    with self.subTest('resumes_from_its_own_checkpoints'):
      shutil.rmtree(source.experiment_dir)
      run = config.build()
      _assert_equal(_run_without_calibration(run), trained)

  @pytest.mark.slow
  def test_refuses_another_optimizer_or_model(self):
    source, _ = self._source(stages=[{'steps': 1, 'rollout': '2h'}])

    with self.subTest('another_optimizer_without_reset'):
      decay = train.LearningRateDecayConfig(
          transition_begin=0, transition_steps=10, decay_rate=0.5
      )
      config = dataclasses.replace(
          _warm_start(
              source, 'other_optimizer', checkpoint=_train_checkpoint(source, 1)
          ),
          optimizer=train.OptimizerConfig(decay=decay),
      )
      with self.assertRaisesRegex(ValueError, 'reset_optimizer_state'):
        _run_without_calibration(config.build())

    with self.subTest('another_model'):
      config = _warm_start(
          source, 'other_model', checkpoint=_train_checkpoint(source, 1)
      )
      config = dataclasses.replace(
          config, model=dataclasses.replace(config.model, tracers=[])
      )
      with (
          mock.patch.object(config.model_data, 'load') as load,
          self.assertRaisesRegex(
              ValueError, r"differs .*\['tracers'\].*init_from"
          ),
      ):
        config.run()
      # It fails before loading anything.
      load.assert_not_called()

    with self.subTest('a_missing_checkpoint'):
      config = _warm_start(
          source, 'missing', checkpoint=_train_checkpoint(source, 5)
      )
      with self.assertRaisesRegex(ValueError, 'no training checkpoint at'):
        config.build()

    with self.subTest('a_checkpoint_of_its_own'):
      with self.assertRaisesRegex(ValueError, "run's own experiment_dir"):
        dataclasses.replace(
            source,
            init_from=train.InitFromConfig(_train_checkpoint(source, 1)),
        )

  @pytest.mark.slow
  def test_starts_from_the_flat_layout_of_older_runs(self):
    source, source_run = self._source(stages=[{'steps': 1, 'rollout': '2h'}])
    state, statistics = self._checkpoint(source, source_run, 1)
    # The checkpoint as runs from before named items and train_checkpoints
    # saved it.
    old = os.path.join(os.path.dirname(source.experiment_dir), 'old')
    with ocp.CheckpointManager(os.path.join(old, 'checkpoints')) as checkpoints:
      leaves = jax.tree.leaves((state, statistics))
      checkpoints.save(1, args=ocp.args.StandardSave(leaves))
      checkpoints.wait_until_finished()

    flat = os.path.join(old, 'checkpoints', '1')

    with self.subTest('cannot_continue_without_a_recorded_step'):
      config = _warm_start(source, 'continued', checkpoint=flat)
      with self.assertRaisesRegex(
          ValueError, 'records no step.*reset_optimizer_state'
      ):
        config.build()

    with self.subTest('resets_with_another_optimizer'):
      decay = train.LearningRateDecayConfig(
          transition_begin=0, transition_steps=10, decay_rate=0.5
      )
      optimizer = train.OptimizerConfig(decay=decay)
      config = dataclasses.replace(
          _warm_start(
              source, 'reset', checkpoint=flat, reset_optimizer_state=True
          ),
          optimizer=optimizer,
      )
      with self.assertLogs(level='WARNING') as logs:
        run = config.build()
      self.assertTrue(any('records no model config' in l for l in logs.output))
      initial = _run_without_calibration(run, stages=[])
      _assert_equal(initial.params, state.ema_params)
      _assert_equal(initial.ema_params, state.ema_params)
      _assert_equal(initial.opt_state, optimizer.build().init(state.ema_params))
      _assert_equal(run.statistics(), statistics)


def _reference_ema(state: trainer.ExperimentState) -> Any:
  # The trainer's moving average is one `nnx.Param` holding a state.
  ema: Any = state.ema_params['pytree_ema']
  return ema.get_value()


# Version of the code that runs of `_build` record. That of the checkout, as
# `config.build` takes it, can change while a slow test runs, as when a commit
# is made, between runs of one test whose checkpoints are compared with it.
_CODE_VERSION = provenance.CodeVersion(commit='abc123', dirty=True)


def _build(config: train.TrainConfig) -> train.Training:
  """Returns the run of `config`, recording `_CODE_VERSION`."""
  return dataclasses.replace(config.build(), code_version=_CODE_VERSION)


# A metric of the evaluation of `_write_config`, as logged.
_EVAL_RMSE = 'eval_ema/eval.era5:pressure.rmse_P500_2h/temperature'


def _logged(experiment_dir: str, metric: str) -> dict[int, float]:
  """Returns the values of `metric` that a run saved as JSON, by step."""
  split, key = metric.split('/', 1)
  directory = os.path.join(experiment_dir, 'metrics')
  values = {}
  for name in os.listdir(directory):
    with open(os.path.join(directory, name)) as f:
      # Files are named `metrics_<step>.json`.
      values[int(name[len('metrics_') : -len('.json')])] = json.load(f)[split][
          key
      ]
  return values


def _best_of(values: dict[int, float], mode: str) -> int:
  """Returns the first step of the lowest or highest of `values`."""
  pick = min if mode == 'min' else max
  return pick(sorted(values), key=lambda step: values[step])


class BestCheckpointsTest(absltest.TestCase):
  """A run keeping the checkpoints of its best evaluations."""

  def _best_dir(self, config: train.TrainConfig, name: str) -> str:
    return os.path.join(config.experiment_dir, 'best', name)

  def _assert_best(
      self,
      config: train.TrainConfig,
      run: train.Training,
      name: str,
      metric: str,
      mode: str,
  ) -> int:
    """Asserts the best checkpoints of `name` are of the best logged step.

    Returns:
      The step of the best checkpoints.
    """
    values = _logged(config.experiment_dir, metric)
    step = _best_of(values, mode)
    directory = self._best_dir(config, name)
    # No checkpoints are left partly replaced.
    self.assertCountEqual(
        os.listdir(directory), ['train_checkpoint', 'inference_checkpoint']
    )
    path = os.path.join(directory, 'train_checkpoint')
    metadata = checkpointing.custom_metadata(path)
    self.assertEqual(metadata['step'], step)
    self.assertEqual(
        metadata['best'],
        {
            'criterion': name,
            'metric': metric,
            'mode': mode,
            'value': values[step],
        },
    )
    self.assertEqual(metadata['metrics'][metric], values[step])
    self.assertEqual(metadata['git_commit'], _CODE_VERSION.commit)
    inference = os.path.join(directory, 'inference_checkpoint')
    self.assertEqual(inference_checkpoint.custom_metadata(inference), metadata)
    state, _ = checkpointing.restore(
        path, run.trainer.init(run.model), run.statistics()
    )
    _assert_holds_parameters(inference, state.ema_params)
    scheduled = _train_checkpoint(config, step)
    if os.path.exists(scheduled):
      expected, _ = checkpointing.restore(
          scheduled, run.trainer.init(run.model), run.statistics()
      )
      _assert_equal(state, expected)
    return step

  @pytest.mark.slow
  def test_keeps_the_best_checkpoints_through_resuming_and_warm_starts(self):
    best = {
        'lowest': {'metric': _EVAL_RMSE, 'mode': 'min'},
        'highest': {'metric': _EVAL_RMSE, 'mode': 'max'},
    }
    config = _train_config(
        self, wandb=None, checkpoints={'save_every': 1, 'best': best}
    )
    run = _build(config)
    run.run()

    with self.subTest('of_the_best_evaluations'):
      # Evaluated at steps 0, 1 and 2.
      self.assertLen(_logged(config.experiment_dir, _EVAL_RMSE), 3)
      for name, criterion in best.items():
        self._assert_best(config, run, name, _EVAL_RMSE, criterion['mode'])

    with self.subTest('scheduled_checkpoints_record_their_metrics'):
      values = _logged(config.experiment_dir, _EVAL_RMSE)
      for step in (1, 2):
        metadata = checkpointing.custom_metadata(
            _train_checkpoint(config, step)
        )
        self.assertEqual(metadata['metrics'][_EVAL_RMSE], values[step])

    with self.subTest('through_resuming'):
      # A third stage, from which the run resumes at step 2.
      config = dataclasses.replace(
          config, stages=[*config.stages, config.stages[-1]]
      )
      run = _build(config)
      run.run()
      self.assertLen(_logged(config.experiment_dir, _EVAL_RMSE), 4)
      for name, criterion in best.items():
        self._assert_best(config, run, name, _EVAL_RMSE, criterion['mode'])

    with self.subTest('warm_start_from_the_best'):
      path = os.path.join(self._best_dir(config, 'lowest'), 'train_checkpoint')
      metadata = checkpointing.custom_metadata(path)
      warm = _warm_start(config, 'warm', checkpoint=path)
      with self.assertLogs(level='INFO') as logs:
        warm_run = warm.build()
      self.assertTrue(
          any(
              'best training checkpoint of its run by lowest' in line
              and f'step {metadata["step"]},' in line
              and str(metadata['best']['value']) in line
              for line in logs.output
          ),
          logs.output,
      )
      expected, _ = checkpointing.restore(
          path, warm_run.trainer.init(warm_run.model), warm_run.statistics()
      )
      _assert_equal(_run_without_calibration(warm_run, stages=[]), expected)

  @pytest.mark.slow
  def test_keeps_the_best_checkpoints_by_the_loss_of_an_evaluation(self):
    metric = 'eval_ema/eval.loss.total'
    # Stages of the rollouts and target times of the evaluation, whose
    # batches the loss evaluation also takes, so that both evaluate the
    # loss of the same rollouts.
    stage = {'steps': 1, 'rollout': '2h', 'target_interval': '1h'}
    base = _train_config(self, wandb=None)
    config = dataclasses.replace(
        base,
        stages=[train.StageConfig(**stage)] * 2,
        evals=[dataclasses.replace(base.evals[0], loss=True)],
        checkpoints=train.CheckpointConfig(
            save_every=1,
            best={'lowest': train.BestCheckpointConfig(metric, 'min')},
        ),
    )
    run = _build(config)
    run.run()

    with self.subTest('equals_the_loss_of_the_same_rollouts'):
      directory = os.path.join(config.experiment_dir, 'metrics')
      for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name)) as f:
          metrics = json.load(f)
        for split in ('train', 'eval', 'eval_ema'):
          values = metrics[split]
          expected = {
              f'eval.{k}': v for k, v in values.items() if k.startswith('loss')
          }
          self.assertIn('eval.loss.total', expected)
          actual = {k: values[k] for k in expected}
          # Both are of the same computation, which XLA may compile into
          # differently fused float32 operations.
          np.testing.assert_allclose(
              list(actual.values()),
              list(expected.values()),
              rtol=1e-5,
              err_msg=f'{name} {split}',
          )

    with self.subTest('of_the_best_evaluation'):
      # Evaluated at steps 0, 1 and 2.
      self.assertLen(_logged(config.experiment_dir, metric), 3)
      self._assert_best(config, run, 'lowest', metric, 'min')


class ReferenceInitialCheckpointTest(absltest.TestCase):
  """terrax's warm start takes what `InitFromTest` checks a run takes.

  But for the moving average terrax resets to, which a terrax bug makes
  differ, see below.
  """

  @pytest.mark.slow
  def test_starts_from_another_experiments_checkpoint(self):
    model = training_test_utils.tiny_model()
    source_dir = self.create_tempdir().full_path
    source = training_test_utils.rollout_trainer(
        terrax_model.TerraxModel(nnx.clone(model)), source_dir
    )
    _, auto_restart, state = source.initialize_experiment()
    batches, train_step, _ = source.build_train_and_eval_iterators(0)
    state, _ = train_step(state, 0, *next(batches))
    # A step the trainer's checkpoint interval saves at.
    step = 10
    source.save_checkpoint(step, auto_restart, state)
    source.checkpoint_manager.wait_until_finished()
    # A terrax bug, fixed by https://github.com/neuralgcm/terrax/pull/204,
    # updates the moving average once more with the latest parameters before
    # saving it, so its reset starts from that rather than from the moving
    # average it trains with, which `training.Trainer`'s equals and plus
    # resets to.
    # TODO: once the pinned terrax has that fix, expect
    # `_reference_ema(state)` here, compared exactly below.
    decay = 1 - 2 / (training_test_utils.EMA_NUM_STEPS + 1)
    ema_params = jax.tree.map(
        lambda ema, params: decay * ema + (1 - decay) * params,
        _reference_ema(state),
        state.params,
    )

    def initial(reset_optimizer_state):
      reference = training_test_utils.rollout_trainer(
          terrax_model.TerraxModel(nnx.clone(model)),
          self.create_tempdir().full_path,
          initial_checkpoint=trainer.InitialCheckpoint(
              checkpoint_dir=os.path.join(source_dir, 'checkpoints'),
              reset_optimizer_state=reset_optimizer_state,
          ),
      )
      start, _, initial_state = reference.initialize_experiment()
      return start, initial_state

    with self.subTest('continues_the_whole_state_at_its_step'):
      start, initial_state = initial(reset_optimizer_state=False)
      self.assertEqual(start, step)
      _assert_equal(initial_state, state)

    with self.subTest('resets_to_the_moving_average'):
      start, initial_state = initial(reset_optimizer_state=True)
      self.assertEqual(start, 0)
      # The expected value, computed here eagerly to match the terrax bug
      # above that terrax computes jitted, is equal to float32 rounding, a few
      # units in the last place. TODO: compare exactly once the pinned terrax
      # has https://github.com/neuralgcm/terrax/pull/204.
      close = functools.partial(np.testing.assert_allclose, rtol=1e-6, atol=0)
      jax.tree.map(close, initial_state.params, ema_params)
      jax.tree.map(close, _reference_ema(initial_state), ema_params)
      _assert_equal(
          initial_state.opt_state,
          training_test_utils.DEMO_OPTIMIZER.init(ema_params),
      )
      # Statistics and other variables that are not trained.
      _assert_equal(initial_state.non_params, state.non_params)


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
    self._assert_raises('save_every', checkpoints={'save_every': 0})
    self._assert_raises(
        'preserve_every', checkpoints={'save_every': 2, 'preserve_every': 3}
    )
    self._assert_raises('preserve_every', checkpoints={'preserve_every': 0})
    self._assert_raises(
        'save_after_seconds', checkpoints={'save_after_seconds': 0}
    )
    calibration = dict(self.config['calibration'], batch_count=0)
    self._assert_raises('batch_count', calibration=calibration)

  def test_init_from(self):
    with self.subTest('is_unset_in_configs_without_it'):
      self.assertNotIn('init_from', self.config)
      self.assertIsNone(train.TrainConfig.from_dict(self.config).init_from)
    with self.subTest('parses'):
      init_from = {'checkpoint': '/a/best', 'reset_optimizer_state': True}
      config = train.TrainConfig.from_dict(
          self.config | {'init_from': init_from}
      )
      self.assertEqual(
          config.init_from,
          train.InitFromConfig(
              checkpoint='/a/best', reset_optimizer_state=True
          ),
      )
    own = self.config['experiment_dir']
    for init_from, regex in [
        ({'checkpoint': ''}, 'must not be empty'),
        ({'checkpoint': own + '/'}, "run's own experiment_dir"),
        (
            {'checkpoint': own + '/train_checkpoints/1'},
            "run's own experiment_dir",
        ),
    ]:
      with self.subTest(init_from=init_from):
        self._assert_raises(regex, init_from=init_from)

  def test_best_checkpoints(self):
    rmse = 'eval_ema/eval.era5:pressure.rmse_P500_2h/temperature'
    with self.subTest('parses_logged_metrics'):
      best = {
          'rmse': {'metric': rmse, 'mode': 'min'},
          'highest': {'metric': rmse, 'mode': 'max'},
      }
      config = train.TrainConfig.from_dict(
          self.config | {'checkpoints': {'best': best}}
      )
      self.assertEqual(
          config.checkpoints.best_criteria(),
          [
              checkpointing.BestCriterion('rmse', rmse, 'min'),
              checkpointing.BestCriterion('highest', rmse, 'max'),
          ],
      )
    for name, best, regex in [
        # Not a lead time of the evaluation.
        ('rmse', {'metric': rmse.replace('2h', '3h'), 'mode': 'min'}, 'not'),
        # Without the split it is logged in.
        ('rmse', {'metric': rmse.split('/', 1)[1], 'mode': 'min'}, 'not'),
        ('a/b', {'metric': rmse, 'mode': 'min'}, 'letters'),
    ]:
      with self.subTest(name=name, best=best):
        self._assert_raises(regex, checkpoints={'best': {name: best}})
    for split in ('train', 'eval', 'eval_ema'):
      with self.subTest('of_the_loss_evaluation', split=split):
        # Logged, but its rollouts depend on the stage.
        best = {'loss': {'metric': f'{split}/loss.total', 'mode': 'min'}}
        self._assert_raises('loss evaluation', checkpoints={'best': best})
    with self.subTest('without_evaluations'):
      best = {'rmse': {'metric': rmse, 'mode': 'min'}}
      self._assert_raises('not logged', evals=[], checkpoints={'best': best})
    best = {'loss': {'metric': 'eval_ema/eval.loss.total', 'mode': 'min'}}
    with self.subTest('of_the_loss_of_an_evaluation'):
      evals = [self.config['evals'][0] | {'loss': True}]
      config = train.TrainConfig.from_dict(
          self.config | {'evals': evals, 'checkpoints': {'best': best}}
      )
      self.assertEqual(
          config.checkpoints.best_criteria(),
          [
              checkpointing.BestCriterion(
                  'loss', 'eval_ema/eval.loss.total', 'min'
              )
          ],
      )
    with self.subTest('of_the_loss_of_an_evaluation_without_loss'):
      self._assert_raises('not logged', checkpoints={'best': best})
    with self.subTest('of_another_mode'):
      best = {'rmse': {'metric': rmse, 'mode': 'lowest'}}
      with self.assertRaises(dacite.DaciteError):
        train.TrainConfig.from_dict(
            self.config | {'checkpoints': {'best': best}}
        )

  def test_preserve_stage_ends(self):
    for preserve, boundaries in [(True, (3, 8)), (False, (8,))]:
      with self.subTest(preserve_stage_ends=preserve):
        checkpoints = {'save_every': 2, 'preserve_stage_ends': preserve}
        config = train.TrainConfig.from_dict(
            self.config | {'checkpoints': checkpoints}
        )
        # The last step is a boundary either way, so that it is saved.
        schedule = config.checkpoints.build([3, 8])
        self.assertEqual(schedule.boundaries, boundaries)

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
    ]:
      with self.subTest(stage=stage):
        self._assert_raises(regex, stages=[stage])

  def test_min_level_without_levels_raises(self):
    model_data = demo_test_utils.model_data()
    targets = train.TargetsConfig(
        variables={'temperature': 1.0},
        scales='pressure_correction',
        min_level=10.0,
    )
    with self.assertRaisesRegex(ValueError, 'no vertical levels'):
      targets.build({'temperature': _GRID}, model_data, [], [])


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
    self.assertEqual(config.checkpoints.save_every, 500)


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

  def test_checkpoints(self):
    config = train.TrainConfig.from_dict(DEMO_TRAINING)
    demo_config = self.demo['checkpoint_config']
    checkpoints = config.checkpoints
    self.assertEqual(checkpoints.save_every, demo_config.save_interval_steps)
    self.assertEqual(checkpoints.preserve_every, demo_config.keep_every_n_steps)

  def test_init_from(self):
    # The demo starts from scratch, and a warm start continues the optimizer
    # state by default as terrax's does.
    self.assertIsNone(train.TrainConfig.from_dict(DEMO_TRAINING).init_from)
    initial = self.demo['initial_checkpoint']
    self.assertIsNone(initial.checkpoint_dir)
    default = train.InitFromConfig(checkpoint='/a/train_checkpoints/1')
    self.assertEqual(
        default.reset_optimizer_state,
        trainer.InitialCheckpoint().reset_optimizer_state,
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
                train.NORMALIZATION_STATISTICS,
            )
        )
    )
    actual = dict(
        nnx.to_flat_state(nnx.state(model, train.NORMALIZATION_STATISTICS))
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

  def test_metric_keys(self):
    metrics = ['eval.era5:pressure.rmse_P500_12h/temperature']
    for overrides, expected in [
        ({}, metrics),
        ({'loss': True}, [*metrics, 'eval.loss.total']),
        ({'loss': True, 'metrics': {}}, ['eval.loss.total']),
    ]:
      with self.subTest(**overrides):
        config = self._config(
            **{
                'metrics': {
                    'era5:pressure': train.EvalMetricsConfig(
                        variables=['temperature'],
                        levels=[500],
                        lead_times_in_hours=[12],
                        metrics=['rmse'],
                    )
                }
            }
            | overrides
        )
        self.assertEqual(config.metric_keys(), expected)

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
