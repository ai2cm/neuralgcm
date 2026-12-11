"""Tests for `reference_train`."""

import dataclasses
import json
import os

from absl.testing import absltest
from neuralgcm.plus import reference_train
from neuralgcm.plus import train
from neuralgcm.plus import train_test
import numpy as np
from terrax.training import checkpointing
import yaml


def _config(root: str) -> train.TrainConfig:
  with open(train_test.write_config(root)) as f:
    config = train.TrainConfig.from_dict(yaml.safe_load(f))
  return dataclasses.replace(config, wandb=None)


class ReferenceTrainTest(absltest.TestCase):

  def test_trains(self):
    config = _config(self.create_tempdir().full_path)
    reference_train.run(config)

    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    manager = checkpointing.read_only_manager(checkpoints)
    self.assertEqual(manager.latest_step(), 2)
    with self.subTest('saves_config_in_checkpoints'):
      metadata = manager.metadata().custom_metadata
      self.assertEqual(
          metadata[reference_train.CONFIG_METADATA_KEY],
          dataclasses.asdict(config),
      )
    with self.subTest('saves_metrics'):
      metrics_dir = os.path.join(config.experiment_dir, 'metrics')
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
    with self.subTest('saves_config'):
      with open(os.path.join(config.experiment_dir, 'config.yaml')) as f:
        self.assertEqual(yaml.safe_load(f), dataclasses.asdict(config))

  def test_needs_an_evaluation(self):
    config = dataclasses.replace(
        _config(self.create_tempdir().full_path), evals=[]
    )
    with self.assertRaisesRegex(ValueError, 'evaluation'):
      reference_train.build_trainer(config)


if __name__ == '__main__':
  absltest.main()
