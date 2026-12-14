"""Restoring a neuralgcm.plus training checkpoint's model."""

import dataclasses
import os
import tempfile

from absl.testing import absltest
from flax import nnx
import jax
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import train
from neuralgcm.plus import train_test
import numpy as np
import yaml

from ngcm_tools.scoring import plus_forecasts


def _leaves(tree) -> list[np.ndarray]:
  return jax.device_get(jax.tree.leaves(tree))


class ModelFromPlusCheckpointTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    directory = tempfile.TemporaryDirectory()
    cls.addClassCleanup(directory.cleanup)
    cls.root = directory.name
    with open(train_test._write_config(cls.root)) as f:  # pylint: disable=protected-access
      config = yaml.safe_load(f)
    config |= {
        'evals': [],
        'wandb': None,
        'experiment_dir': os.path.join(cls.root, 'run'),
        # an average over enough steps that it differs from the parameters
        'ema_num_steps': 10,
    }
    train_config = train.TrainConfig.from_dict(config)
    # `TrainConfig.run` writes its config.yaml, then runs as here, keeping the statistics this test needs
    os.makedirs(train_config.experiment_dir)
    with open(
        os.path.join(train_config.experiment_dir, plus_forecasts.CONFIG_FILE),
        'w',
    ) as f:
      yaml.safe_dump(dataclasses.asdict(train_config), f, sort_keys=False)
    run = train_config.build()
    cls.trained = run.run()
    cls.statistics = run.statistics()
    cls.checkpoints = os.path.join(config['experiment_dir'], 'checkpoints')
    cls.step = max(int(name) for name in os.listdir(cls.checkpoints))

  def test_restores_the_moving_average_and_the_statistics(self):
    config = plus_forecasts.run_config(self.checkpoints)
    model = plus_forecasts.model_from_plus_checkpoint(
        self.checkpoints, self.step, config
    )
    restored = _leaves(nnx.state(model, nnx.Param))
    for actual, expected in zip(
        restored, _leaves(self.trained.ema_params), strict=True
    ):
      np.testing.assert_array_equal(actual, expected)
    self.assertFalse(
        all(
            np.array_equal(actual, trained)
            for actual, trained in zip(
                restored, _leaves(self.trained.params), strict=True
            )
        ),
        'the moving average equals the parameters, so the test cannot tell'
        ' them apart',
    )
    for actual, expected in zip(
        _leaves(nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)),
        _leaves(self.statistics),
        strict=True,
    ):
      np.testing.assert_array_equal(actual, expected)

  def test_refuses_a_step_without_a_checkpoint(self):
    config = plus_forecasts.run_config(self.checkpoints)
    with self.assertRaisesRegex(ValueError, 'no checkpoint of step 12345'):
      plus_forecasts.model_from_plus_checkpoint(self.checkpoints, 12345, config)

  def test_refuses_a_directory_without_a_run_config(self):
    with tempfile.TemporaryDirectory() as directory:
      with self.assertRaisesRegex(FileNotFoundError, 'not a plus training run'):
        plus_forecasts.run_config(os.path.join(directory, 'checkpoints'))


if __name__ == '__main__':
  absltest.main()
