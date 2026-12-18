"""Tests of evaluations during training rolling out each device's samples."""

import tempfile
from unittest import mock

from absl.testing import absltest
import numpy as np
from neuralgcm.plus import per_device
from neuralgcm.plus import train
from neuralgcm.plus import train_free_run_test
from neuralgcm.plus import train_test
from neuralgcm.plus import training
import pytest
import yaml


def _config(root: str) -> train.TrainConfig:
  """The config of `train_test`, without its wandb run."""
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  return train.TrainConfig.from_dict(config | {'wandb': None})


def _sharded_eval_step_fn(self, *args):
  """`Trainer.eval_step_fn` without `unsharded`: rollouts sharded by XLA."""
  return _EVAL_STEP_FN(self, *args[:4])


_EVAL_STEP_FN = training.Trainer.eval_step_fn


# Each test compiles a training run's evaluation rollouts. The subclasses
# inherit the mark.
@pytest.mark.slow
class EvaluationOn8DevicesTest(absltest.TestCase):
  """Evaluations on the 8 test devices, a batch axis of 4 by an ensemble of 2.

  The loss is evaluated over the second stage's rollouts, after its
  pushforward.
  """

  DEVICES = 8

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._devices = train_free_run_test._devices(cls.DEVICES)  # pylint: disable=protected-access
    cls._devices.__enter__()
    cls._root = tempfile.TemporaryDirectory()
    config = _config(cls._root.name)
    cls.training = config.build()
    train_free_run_test._calibrate(cls.training)  # pylint: disable=protected-access
    with mock.patch.object(
        training.Trainer, 'eval_step_fn', _sharded_eval_step_fn
    ):
      cls.sharded = config.build()
    train_free_run_test._calibrate(cls.sharded)  # pylint: disable=protected-access
    cls.state = cls.training.trainer.init(cls.training.model)

  @classmethod
  def tearDownClass(cls):
    cls._root.cleanup()
    cls._devices.close()
    super().tearDownClass()

  def _evaluations(self, run: train.Training) -> list[train._Evaluation]:  # pylint: disable=protected-access
    stage = run.stages[1]
    self.assertGreater(stage.pushforward, np.timedelta64(0, 's'))
    assert run.loss_evaluation is not None
    evaluations = [run.loss_evaluation(stage)]
    for evaluation in run.evaluations():
      # The config has no free runs.
      assert isinstance(evaluation, train._Evaluation)  # pylint: disable=protected-access
      evaluations.append(evaluation)
    return evaluations

  def test_matches_rollouts_sharded_by_xla(self):
    for evaluation, sharded in zip(
        self._evaluations(self.training),
        self._evaluations(self.sharded),
        strict=True,
    ):
      for name in ['train_data', 'eval_data']:
        params = self.state.params
        actual = evaluation._values(params, getattr(evaluation, name))  # pylint: disable=protected-access
        expected = sharded._values(params, getattr(sharded, name))  # pylint: disable=protected-access
        self.assertNotEmpty(expected)
        self.assertCountEqual(actual, expected)
        for key, value in expected.items():
          with self.subTest(f'{name} {key}'):
            self.assertTrue(np.isfinite(value))
            np.testing.assert_allclose(actual[key], value, rtol=1e-5)

  def test_rollouts_compile_once_without_collectives(self):
    # Samples are independent and fields not spatially sharded, so a rollout
    # must not exchange data between devices: a collective in an
    # evaluation's loop deadlocked training on 8 GPUs.
    compiled = []
    compile_without_collectives = per_device.compile_without_collectives

    def compile_and_record(fn, args, description):
      program = compile_without_collectives(fn, args, description)
      hlo = program.as_text()
      assert hlo is not None
      compiled.append(hlo)
      return program

    with mock.patch.object(
        per_device, 'compile_without_collectives', compile_and_record
    ):
      evaluations = self._evaluations(self.training)
      for evaluation in evaluations:
        evaluation.evaluate(self.state)
    # One program for each evaluation, for training data and evaluation
    # data, both of parameters and of their moving average.
    self.assertLen(compiled, len(evaluations))
    for hlo in compiled:
      self.assertEqual(sum(per_device.collective_counts(hlo).values()), 0)

  def test_collective_in_rollout_raises(self):
    evaluation, *_ = self._evaluations(self.training)
    with mock.patch.object(
        per_device, 'collective_counts', return_value={'all-gather': 1}
    ):
      with self.assertRaisesRegex(RuntimeError, 'all-gather'):
        evaluation.evaluate(self.state)


class EvaluationOn4DevicesTest(EvaluationOn8DevicesTest):
  """Evaluations on 4 devices: 2 samples on each device of a batch axis of 2."""

  DEVICES = 4


class EvaluationOn2DevicesTest(EvaluationOn8DevicesTest):
  """Evaluations on 2 devices: every sample on the one device of the batch axis."""

  DEVICES = 2


class EvaluationOn1DeviceTest(EvaluationOn8DevicesTest):
  """Evaluations on 1 device."""

  DEVICES = 1


class SpatialShardingTest(absltest.TestCase):

  def test_evaluations_keep_rollouts_sharded_by_xla(self):
    with train_free_run_test._devices(8):  # pylint: disable=protected-access
      config = _config(self.create_tempdir().full_path)
      options = train.Parallelism(
          z_shards=2, field_partitions={'horizontal': {}, 'vertical': {}}
      )
      run = config.build(options)
      with mock.patch.object(
          training.Trainer, 'eval_step_fn', autospec=True
      ) as eval_step_fn:
        assert run.loss_evaluation is not None
        run.loss_evaluation(run.stages[0])
      self.assertIsNone(eval_step_fn.call_args.args[5])


if __name__ == '__main__':
  absltest.main()
