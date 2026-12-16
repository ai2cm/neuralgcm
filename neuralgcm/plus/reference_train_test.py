"""Tests for training with the reference backend."""

import dataclasses
import json
import os

from absl.testing import absltest
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training_test_utils
import numpy as np
import pytest
from terrax.training import checkpointing
import yaml


def _config(root: str, model_overrides=None) -> train.TrainConfig:
  with open(train_test.write_config(root)) as f:
    values = yaml.safe_load(f)
  values['model'] |= model_overrides or {}
  config = train.TrainConfig.from_dict(values)
  return dataclasses.replace(config, wandb=None)


def _random_model(model: dict) -> dict:
  """Overrides of `model` adding random processes of every kind.

  A shared random process is read by the learned physics and an operator, and
  an assimilation correction samples its own, so that the random processes of
  every key of a plus model are sampled and shared modules are built.
  """
  physics = model['learned_physics'] | {'shared_randomness': ['shared_grf']}
  operator = model['operators']['era5:pressure']
  operator = operator | {
      'config': operator['config'] | {'shared_randomness': ['shared_grf']}
  }
  source = model['assimilation_sources']['pressure'] | {
      'correction': {
          'network': model['learned_physics']['network'],
          'correction_scales': 'assimilation_correction',
          'features': ['lon_lat'],
          'randomness': {'assimilate_grf': {}},
      }
  }
  return {
      'shared_randomness': {'shared_grf': {}},
      'learned_physics': physics,
      'operators': {'era5:pressure': operator},
      'assimilation_sources': {'pressure': source},
  }


def _metrics(experiment_dir: str, step: int) -> dict:
  path = os.path.join(experiment_dir, 'metrics', f'metrics_{step:06d}.json')
  with open(path) as f:
    return json.load(f)


class ReferenceTrainTest(absltest.TestCase):

  @pytest.mark.slow
  def test_trains(self):
    config = _config(self.create_tempdir().full_path)
    config.run_reference()

    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    manager = checkpointing.read_only_manager(checkpoints)
    self.assertEqual(manager.latest_step(), 2)
    with self.subTest('saves_config_in_checkpoints'):
      metadata = manager.metadata().custom_metadata
      assert metadata is not None
      self.assertEqual(
          metadata[train.REFERENCE_CONFIG_METADATA_KEY],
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

  @pytest.mark.slow
  def test_matches_plus_training(self):
    root = self.create_tempdir().full_path
    config = _config(
        root, _random_model(training_test_utils.tiny_model_config())
    )
    plus = dataclasses.replace(
        config, experiment_dir=os.path.join(root, 'plus')
    )
    reference = dataclasses.replace(
        config, experiment_dir=os.path.join(root, 'reference')
    )
    plus.run()
    reference.run_reference()

    # The rollouts and training steps of the two backends are different
    # programs, which XLA compiles to different orders of floating point
    # operations, so metrics agree only to round-off, which Adam amplifies by
    # normalizing small gradients by their magnitude. The largest measured
    # relative difference is 4e-6, after two steps, so the tolerance is 1e-4.
    # Differences of sampling, initialization or averaging of parameters
    # differed by 4e-4 or more. The `train` metrics of the reference are the
    # loss on evaluation batches, see `reference_train`.
    for step in range(3):
      expected = _metrics(plus.experiment_dir, step)
      actual = _metrics(reference.experiment_dir, step)
      for split in ('eval', 'eval_ema'):
        with self.subTest(step=step, split=split):
          self.assertEqual(set(actual[split]), set(expected[split]))
          for key, value in expected[split].items():
            np.testing.assert_allclose(
                actual[split][key], value, rtol=1e-4, err_msg=key
            )

  def test_needs_an_evaluation(self):
    config = dataclasses.replace(
        _config(self.create_tempdir().full_path), evals=[]
    )
    with self.assertRaisesRegex(ValueError, 'evaluation'):
      config.build_reference_trainer()


if __name__ == '__main__':
  absltest.main()
