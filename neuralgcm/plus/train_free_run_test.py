"""Tests of free runs during training, with a small model and data."""

import contextlib
import copy
import dataclasses
import json
import math
import os
import tempfile
from unittest import mock

from absl.testing import absltest
import jax
from neuralgcm.plus import per_device
from neuralgcm.plus import train
from neuralgcm.plus import train_test
import numpy as np
import pytest
from terrax.training import train_utils
import yaml

# Six hours of hourly outputs, run in chunks of two hours or in one chunk.
_FREE_RUN = {
    'name': 'free_run',
    'cadence': 1,
    'duration': '6h',
    'output_interval': '1h',
    'chunk': '2h',
}


def _config(root: str, **changes) -> dict:
  """The config of `train_test`, without its evaluation or wandb run."""
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  return config | {'evals': [], 'wandb': None} | changes


def _calibrate(run: train.Training) -> None:
  """Sets the normalization statistics of `run`, whose config calibrates."""
  assert run.calibrate is not None
  run.calibrate()


def _leaves(tree) -> list[np.ndarray]:
  """Returns the arrays of `tree` on the host, keys as their data."""

  def data(x):
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
      return jax.random.key_data(x)
    return x

  return [
      np.asarray(x)
      for x in jax.device_get(jax.tree.map(data, jax.tree.leaves(tree)))
  ]


def _devices(count: int) -> contextlib.ExitStack:
  """Returns a context in which jax sees only the first `count` devices.

  Training lays out its mesh, and terrax's loader its shards, over all of
  jax's devices, so a run on `count` of the 8 test devices is a run on a
  machine with `count` devices.
  """
  devices = jax.devices()[:count]
  stack = contextlib.ExitStack()
  for name in ['devices', 'local_devices']:
    stack.enter_context(
        mock.patch.object(jax, name, lambda *_, **__: list(devices))
    )
  for name in ['device_count', 'local_device_count']:
    stack.enter_context(
        mock.patch.object(jax, name, lambda *_, **__: len(devices))
    )
  # Its device mesh is of all devices; terrax then reshapes `jax.devices()`.
  stack.enter_context(
      mock.patch.object(
          train_utils.mesh_utils,
          'create_device_mesh',
          side_effect=NotImplementedError,
      )
  )
  return stack


class _Interrupted(Exception):
  pass


def _interrupted_after(batches, count: int):
  """Returns `batches`, raising `_Interrupted` instead of batch `count`."""

  def limited(timedelta):
    iterator = batches(timedelta)
    for _ in range(count):
      yield next(iterator)
    raise _Interrupted()

  return limited


class FreeRunTest(absltest.TestCase):
  """Free runs on the 8 test devices, a batch axis of 4 by an ensemble of 2."""

  DEVICES = 8
  # Batch slots, ensemble members, and devices of the batch and ensemble axes:
  # six members are the 2 ensemble members of 4 copies of the initial
  # condition, one on each device of the batch axis.
  LAYOUT: tuple[int, int, int, int] = (4, 2, 4, 2)

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._devices = _devices(cls.DEVICES)
    cls._devices.__enter__()
    cls._root = tempfile.TemporaryDirectory()
    root = cls._root.name
    config = _config(
        root,
        free_run_evals=[
            _FREE_RUN | {'name': 'chunked'},
            _FREE_RUN | {'name': 'whole', 'chunk': '6h'},
        ],
    )
    cls.training = train.TrainConfig.from_dict(config).build()
    _calibrate(cls.training)
    chunked, whole = cls.training.evaluations()
    assert isinstance(chunked, train._FreeRunEvaluation)  # pylint: disable=protected-access
    assert isinstance(whole, train._FreeRunEvaluation)  # pylint: disable=protected-access
    cls.chunked, cls.whole = chunked, whole
    cls.state = cls.training.trainer.init(cls.training.model)

  @classmethod
  def tearDownClass(cls):
    cls._root.cleanup()
    cls._devices.close()
    super().tearDownClass()

  def _member_layout(self) -> tuple[int, int, int, int]:
    """Returns the batch and ensemble sizes, and their devices."""
    run = self.chunked.run
    spmd_mesh = run.mesh.spmd_mesh
    assert spmd_mesh is not None
    shape = spmd_mesh.shape
    return run.batch_size, run.ensemble_size, shape['batch'], shape['ensemble']

  @pytest.mark.slow
  def test_chunks_match_one_rollout(self):
    params = self.state.ema_params
    chunked_state, chunked_acc, chunked_count = self.chunked.run.run(params)
    whole_state, whole_acc, whole_count = self.whole.run.run(params)
    self.assertEqual((chunked_count, whole_count), (3, 1))
    for actual, expected in [
        (chunked_state, whole_state),
        (chunked_acc, whole_acc),
    ]:
      actual, expected = _leaves(actual), _leaves(expected)
      self.assertLen(actual, len(expected))
      for a, e in zip(actual, expected):
        if np.issubdtype(e.dtype, np.floating):
          self.assertTrue(np.isfinite(e).all())
          np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-6)
        else:
          np.testing.assert_array_equal(a, e)
    chunked = self.chunked.evaluate(self.state).eval_ema
    whole = self.whole.evaluate(self.state).eval_ema
    for key, value in whole.items():
      key = key.removeprefix('whole.')
      if key == 'seconds_per_evaluation':
        continue
      with self.subTest(key):
        self.assertTrue(np.isfinite(value), key)
        np.testing.assert_allclose(chunked[f'chunked.{key}'], value, rtol=1e-5)
    self.assertEqual(self._member_layout(), self.LAYOUT)
    self.assertEqual(whole['whole.members_finite'], 6.0)
    self.assertEqual(whole['whole.days_finite_min'], 0.25)
    days = [whole[f'whole.days_finite/member{i}'] for i in range(6)]
    self.assertEqual(days, [0.25] * 6)
    self.assertNotIn('whole.days_finite/member6', whole)
    # Members have their own keys, so their states differ.
    drift = 'whole.t850_drift_q1'
    self.assertLess(whole[f'{drift}_min'], whole[f'{drift}_max'])

  def test_chunks_compile_once_without_collectives(self):
    # Members are independent and fields not spatially sharded, so a chunk
    # must not exchange data between devices: a collective in the chunk's
    # loop deadlocked a free run on 8 GPUs.
    run = self.chunked.run
    run.run(self.state.ema_params)
    # Three chunks of two outputs share one program.
    self.assertEqual(list(run._compiled), [2])  # pylint: disable=protected-access
    hlo = run._compiled[2].as_text()  # pylint: disable=protected-access
    self.assertEqual(sum(per_device.collective_counts(hlo).values()), 0)
    self.assertNotIn(' conditional(', hlo)

  def test_states_are_sharded_over_members(self):
    run = self.chunked.run
    batch, ensemble, batch_devices, ensemble_devices = self._member_layout()
    members = (batch, ensemble)
    shard = (batch // batch_devices, ensemble // ensemble_devices)
    params = self.state.ema_params
    inputs, forcings = run.chunk_data(0, 2)
    initial = run._init(params, run._non_params, inputs, forcings)  # pylint: disable=protected-access
    final, accumulator, _ = run.run(params)
    del accumulator  # On the host.
    for name, state in [('initial', initial), ('final', final)]:
      leaves = jax.tree.leaves(state)
      per_member = [x for x in leaves if x.shape[:2] == members]
      self.assertNotEmpty(per_member)
      for x in per_member:
        with self.subTest(f'{name} {x.shape}'):
          self.assertEqual(x.sharding.shard_shape(x.shape)[:2], shard)

  @pytest.mark.slow
  def test_free_runs_without_training(self):
    # As `train --free_run_only` runs them.
    with mock.patch.object(
        train.ocp, 'CheckpointManager', side_effect=AssertionError
    ):
      values = self.training.free_runs()
    for name in ['chunked', 'whole']:
      self.assertEqual(values[f'{name}.members_finite'], 6.0)
      self.assertEqual(values[f'{name}.days_finite_min'], 0.25)

  def test_collective_in_chunk_raises(self):
    run = dataclasses.replace(self.chunked.run)
    with mock.patch.object(
        per_device, 'collective_counts', return_value={'all-gather': 1}
    ):
      with self.assertRaisesRegex(RuntimeError, 'all-gather'):
        run.run(self.state.ema_params)

  def test_stops_once_every_member_is_not_finite(self):
    params = jax.tree.map(lambda x: x * np.nan, self.state.ema_params)
    _, accumulator, chunks = self.chunked.run.run(params)
    self.assertEqual(chunks, 1)
    self.assertFalse(np.asarray(accumulator['alive']).any())
    state = dataclasses.replace(self.state, ema_params=params)
    values = self.chunked.evaluate(state).eval_ema
    self.assertEqual(values['chunked.days_finite_min'], 0.0)
    self.assertEqual(values['chunked.members_finite'], 0.0)
    self.assertTrue(math.isnan(values['chunked.time_mean_rmse/t850']))


class FreeRunOn4DevicesTest(FreeRunTest):
  """Free runs on 4 devices: 2 copies on each device of a batch axis of 2."""

  DEVICES = 4
  LAYOUT = (4, 2, 2, 2)


class FreeRunOn2DevicesTest(FreeRunTest):
  """Free runs on 2 devices: 3 copies on one device of the batch axis."""

  DEVICES = 2
  LAYOUT = (3, 2, 1, 2)


class FreeRunOn1DeviceTest(FreeRunTest):
  """Free runs on 1 device: 3 copies of ensembles of 2."""

  DEVICES = 1
  LAYOUT = (3, 2, 1, 1)


# Trains, interrupted and resumed.
@pytest.mark.slow
class ResumeTest(absltest.TestCase):

  def test_run_without_free_run_resumes_with_it(self):
    # A run saved by a config without free runs, as the sweep's runs were,
    # is resumed by the same config with a free run added.
    root = self.create_tempdir().full_path
    config = _config(
        root,
        stages=[{'steps': 4, 'rollout': '2h'}],
        checkpoints={'save_every': 1},
    )
    run = train.TrainConfig.from_dict(config).build()
    run = dataclasses.replace(
        run, batches=_interrupted_after(run.batches, count=2)
    )
    with self.assertRaises(_Interrupted):
      run.run()
    checkpoints = os.path.join(config['experiment_dir'], 'checkpoints')
    self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])

    config['free_run_evals'] = [_FREE_RUN | {'cadence': 2, 'duration': '4h'}]
    resumed = train.TrainConfig.from_dict(config).build()
    with mock.patch.object(
        train.CalibrationConfig, 'calibrate', side_effect=AssertionError
    ):
      state = resumed.run()
    self.assertTrue(all(np.isfinite(x).all() for x in _leaves(state.params)))
    self.assertCountEqual(os.listdir(checkpoints), ['3', '4'])
    # The free run evaluates the state at the step it resumes from, and
    # after the last step.
    metrics_dir = os.path.join(config['experiment_dir'], 'metrics')
    self.assertCountEqual(
        os.listdir(metrics_dir), ['metrics_000002.json', 'metrics_000004.json']
    )
    for name in os.listdir(metrics_dir):
      with open(os.path.join(metrics_dir, name)) as f:
        values = json.load(f)['eval_ema']
      with self.subTest(name):
        self.assertEqual(values['free_run.members_finite'], 6.0)
        self.assertEqual(values['free_run.days_finite_min'], 4 / 24)
        for key in [
            'free_run.t850_drift_q1',
            'free_run.time_mean_rmse/z500',
            'free_run.time_mean_rmse/t850',
            'free_run.time_mean_rmse/u850',
            'free_run.trade_wind_q1',
            'free_run.seconds_per_evaluation',
        ]:
          self.assertTrue(np.isfinite(values[key]), key)


class FreeRunConfigTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.config = _config(
        self.create_tempdir().full_path, free_run_evals=[dict(_FREE_RUN)]
    )

  def _assert_raises(self, regex, config=None, **changes):
    config = copy.deepcopy(config or self.config)
    config['free_run_evals'][0].update(changes)
    with self.assertRaisesRegex(ValueError, regex):
      train.TrainConfig.from_dict(config)

  def test_valid_config(self):
    (free_run,) = train.TrainConfig.from_dict(self.config).free_run_evals
    self.assertEqual(free_run.members, 6)
    self.assertEqual(free_run.start, '2020-01-01T00')
    schedule = free_run.schedule()
    self.assertEqual((schedule.outputs, schedule.chunk_outputs), (6, 2))

  def test_defaults_are_a_year_of_6_hourly_outputs(self):
    free_run = train.FreeRunEvalConfig(name='free_run', cadence=2500)
    schedule = free_run.schedule()
    self.assertEqual(schedule.start, np.datetime64('2020-01-01T00'))
    self.assertEqual(schedule.interval, np.timedelta64(6, 'h'))
    self.assertEqual(schedule.outputs, 366 * 4)
    self.assertEqual(free_run.drift, ['t850'])
    self.assertEqual(free_run.time_mean_rmse, ['z500', 't850', 'u850'])

  def test_invalid_free_runs_raise(self):
    cases = {
        'is the loss evaluation': dict(name='loss'),
        'cadence and members must be positive': dict(cadence=0),
        'members must be positive': dict(members=0),
        'is not a time': dict(start='January'),
        'output_interval must be positive': dict(output_interval='0h'),
        'duration 0h is not a positive multiple': dict(duration='0h'),
        'duration 90min is not a positive multiple': dict(duration='90min'),
        'chunk 30min is not a positive multiple': dict(chunk='30min'),
        r"no fields \['q700'\]": dict(drift=['q700']),
        r"no fields \['v850'\]": dict(trade_wind='v850'),
    }
    for message, changes in cases.items():
      with self.subTest(message):
        self._assert_raises(message, **changes)

  def test_free_run_must_fit_training(self):
    preserve = dict(
        self.config, checkpoints={'save_every': 2, 'preserve_every': 4}
    )
    cases = [
        ('multiple of checkpoints.save_every 2', None, dict(cadence=3)),
        (
            'multiple of checkpoints.preserve_every 4',
            preserve,
            dict(cadence=2),
        ),
        (
            'not a multiple of the model timestep',
            None,
            dict(output_interval='30min', duration='6h', chunk='1h'),
        ),
        (
            'is not a loss target',
            None,
            dict(
                fields={
                    't2m': {
                        'variable': '2m_temperature',
                        'level': 0.0,
                        'data_key': 'era5:surface',
                    }
                },
                cadence=2,
                drift=['t2m'],
                time_mean_rmse=[],
                trade_wind=None,
            ),
        ),
    ]
    config = dict(self.config, checkpoints={'save_every': 2})
    for message, base, changes in cases:
      with self.subTest(message):
        self._assert_raises(message, base or config, **changes)

  def test_names_must_be_unique_across_evaluations(self):
    config = copy.deepcopy(self.config)
    config['free_run_evals'][0]['name'] = 'eval'
    config['evals'] = train_test.DEMO_TRAINING['evals']
    with self.assertRaisesRegex(ValueError, 'unique names'):
      train.TrainConfig.from_dict(config)

  def test_free_run_past_the_data_raises(self):
    config = copy.deepcopy(self.config)
    config['free_run_evals'][0]['duration'] = '24h'
    run = train.TrainConfig.from_dict(config).build()
    with self.assertRaisesRegex(ValueError, 'lacks 13 of the times'):
      run.evaluations()


if __name__ == '__main__':
  absltest.main()
