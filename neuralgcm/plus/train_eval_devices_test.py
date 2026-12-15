"""Tests of evaluations during training rolling out each device's samples."""

import contextlib
from unittest import mock

from absl.testing import absltest
import jax
from neuralgcm.plus import per_device
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training
import numpy as np
import pytest
from terrax.training import train_utils
import yaml


def _config(root: str) -> train.TrainConfig:
  """The config of `train_test`, without its wandb run."""
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  return train.TrainConfig.from_dict(config | {'wandb': None})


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


def _calibrated(config: train.TrainConfig) -> train.Training:
  run = config.build()
  assert run.calibrate is not None
  run.calibrate()
  return run


def _evaluations(run: train.Training) -> list[train._Evaluation]:  # pylint: disable=protected-access
  """Returns the loss evaluation of the first stage and the evaluations."""
  assert run.loss_evaluation is not None
  return [run.loss_evaluation(run.stages[0].timedelta), *run.evaluations()]


def _sharded_eval_step_fn(self, model, evaluations, queries_spec, unsharded):
  """`Trainer.eval_step_fn` without `unsharded`: rollouts sharded by XLA."""
  del unsharded
  return _EVAL_STEP_FN(self, model, evaluations, queries_spec)


_EVAL_STEP_FN = training.Trainer.eval_step_fn


class EvaluationDevicesTest(absltest.TestCase):
  """Evaluations of batches of 4 samples with ensembles of 2 members.

  On 8 devices the mesh has a batch axis of 4 devices by an ensemble axis of
  2, on 4 devices a batch axis of 2, with 2 samples on each of its devices,
  and on 2 devices and 1 device a batch axis of 1, with every sample on it.

  Tests that compile rollouts are marked slow.
  """

  def _check_matches_rollouts_sharded_by_xla(self, devices: int):
    with _devices(devices):
      config = _config(self.create_tempdir().full_path)
      run = _calibrated(config)
      with mock.patch.object(
          training.Trainer, 'eval_step_fn', _sharded_eval_step_fn
      ):
        sharded = _calibrated(config)
        sharded_evaluations = _evaluations(sharded)
      params = run.trainer.init(run.model).params
      for evaluation, reference in zip(
          _evaluations(run), sharded_evaluations, strict=True
      ):
        for name in ['train_data', 'eval_data']:
          actual = evaluation._values(params, getattr(evaluation, name))  # pylint: disable=protected-access
          expected = reference._values(params, getattr(reference, name))  # pylint: disable=protected-access
          self.assertNotEmpty(expected)
          self.assertCountEqual(actual, expected)
          for key, value in expected.items():
            with self.subTest(f'{evaluation.name} {name} {key}'):
              self.assertTrue(np.isfinite(value))
              # Both roll out the same samples with the same keys, in
              # programs that order float32 operations differently.
              np.testing.assert_allclose(actual[key], value, rtol=1e-4)

  @pytest.mark.slow
  def test_matches_rollouts_sharded_by_xla_on_8_devices(self):
    self._check_matches_rollouts_sharded_by_xla(8)

  @pytest.mark.slow
  def test_matches_rollouts_sharded_by_xla_on_4_devices(self):
    self._check_matches_rollouts_sharded_by_xla(4)

  @pytest.mark.slow
  def test_matches_rollouts_sharded_by_xla_on_2_devices(self):
    self._check_matches_rollouts_sharded_by_xla(2)

  @pytest.mark.slow
  def test_matches_rollouts_sharded_by_xla_on_1_device(self):
    self._check_matches_rollouts_sharded_by_xla(1)

  @pytest.mark.slow
  def test_rollouts_compile_once_without_collectives(self):
    # Samples are independent and fields not spatially sharded, so a rollout
    # must not exchange data between devices.
    compiled = []
    compile_without_collectives = per_device.compile_without_collectives

    def compile_and_record(fn, args, description):
      program = compile_without_collectives(fn, args, description)
      compiled.append(per_device.hlo_text(program))
      return program

    run = _calibrated(_config(self.create_tempdir().full_path))
    state = run.trainer.init(run.model)
    with mock.patch.object(
        per_device, 'compile_without_collectives', compile_and_record
    ):
      evaluations = _evaluations(run)
      for evaluation in evaluations:
        evaluation.evaluate(state)
    # One program for each evaluation, for training data and evaluation
    # data, both of parameters and of their moving average.
    self.assertLen(compiled, len(evaluations))
    for hlo in compiled:
      self.assertEqual(sum(per_device.collective_counts(hlo).values()), 0)

  @pytest.mark.slow
  def test_collective_in_rollout_raises(self):
    run = _calibrated(_config(self.create_tempdir().full_path))
    state = run.trainer.init(run.model)
    (evaluation, *_) = _evaluations(run)
    with mock.patch.object(
        per_device, 'collective_counts', return_value={'all-gather': 1}
    ):
      with self.assertRaisesRegex(RuntimeError, 'all-gather'):
        evaluation.evaluate(state)

  def test_spatial_sharding_keeps_rollouts_sharded_by_xla(self):
    config = _config(self.create_tempdir().full_path)
    run = config.build(train.Parallelism(z_shards=2))
    assert run.loss_evaluation is not None
    with mock.patch.object(
        training.Trainer, 'eval_step_fn', autospec=True
    ) as eval_step_fn:
      run.loss_evaluation(run.stages[0].timedelta)
    self.assertIsNone(eval_step_fn.call_args.args[4])

  def test_per_device_rollouts_with_spatial_sharding_raise(self):
    config = _config(self.create_tempdir().full_path)
    run = config.build(train.Parallelism(z_shards=2))
    unsharded = training.Unsharded(run.model, run.trainer.process_observations)
    with self.assertRaisesRegex(ValueError, 'sharded spatially'):
      run.trainer.eval_step_fn(
          run.model, [run.trainer.loss], run.trainer.queries_spec, unsharded
      )


if __name__ == '__main__':
  absltest.main()
