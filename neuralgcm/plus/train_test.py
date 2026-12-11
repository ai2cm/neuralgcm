"""Tests of training a model from a YAML configuration."""

import os

from absl.testing import absltest
import jax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import train
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import yaml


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
      'data': {'datasets': datasets, 'time_sample_offset': '1h'},
      'loss': {
          'targets': {'era5:pressure': list(demo.CORE_PRESSURE_VARS)},
          'scales': {'era5:pressure': 'pressure_correction'},
      },
      'stages': [{'steps': 2, 'rollout': '2h'}],
      'log_every': 1,
      'checkpoint_every': 1,
  }
  path = os.path.join(root, 'config.yaml')
  with open(path, 'w') as f:
    yaml.safe_dump(config, f)
  return path


class TrainTest(absltest.TestCase):

  def test_trains_and_resumes(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    trained = config.run()
    params = jax.tree.leaves(trained.params)
    self.assertTrue(all(np.isfinite(x).all() for x in params))
    # The moving average starts at the initial parameters and lags them, so
    # it differs from the parameters only if training changed them.
    ema = jax.tree.leaves(trained.ema_params)
    self.assertTrue(any((x != y).any() for x, y in zip(params, ema)))
    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])
    with self.subTest('resumes_without_training'):
      resumed = config.run()
      jax.tree.map(np.testing.assert_array_equal, resumed, trained)


if __name__ == '__main__':
  absltest.main()
