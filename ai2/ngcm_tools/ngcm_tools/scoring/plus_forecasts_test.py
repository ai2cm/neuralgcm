"""Restoring a neuralgcm.plus training checkpoint's model."""

import dataclasses
import functools
import os
import tempfile

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.training import data_loading
import numpy as np
import yaml

from ngcm_tools.scoring import plus_forecasts


def _leaves(tree) -> list[np.ndarray]:
  return jax.device_get(jax.tree.leaves(tree))


def _train_run(test_class, **overrides) -> None:
  """Trains a tiny plus run with the config overrides `overrides` in a temporary directory, as `TrainConfig.run`
  would, keeping on `test_class` its directory (`root`), final training state (`trained`), statistics, checkpoints
  directory and last step."""
  directory = tempfile.TemporaryDirectory()
  test_class.addClassCleanup(directory.cleanup)
  test_class.root = directory.name
  with open(train_test._write_config(test_class.root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  config |= {
      'evals': [],
      'wandb': None,
      'experiment_dir': os.path.join(test_class.root, 'run'),
      # an average over enough steps that it differs from the parameters
      'ema_num_steps': 10,
      **overrides,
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
  test_class.trained = run.run()
  test_class.statistics = run.statistics()
  test_class.checkpoints = os.path.join(config['experiment_dir'], 'checkpoints')
  test_class.step = max(
      int(name) for name in os.listdir(test_class.checkpoints)
  )


def _assert_restores_the_moving_average(test) -> nnx.Module:
  """Asserts that `test`'s checkpoint restores into a model of its moving average of parameters; returns the model."""
  config = plus_forecasts.run_config(test.checkpoints)
  model = plus_forecasts.model_from_plus_checkpoint(
      test.checkpoints, test.step, config
  )
  for actual, expected in zip(
      _leaves(nnx.state(model, nnx.Param)),
      _leaves(test.trained.ema_params),
      strict=True,
  ):
    np.testing.assert_array_equal(actual, expected)
  return model


class ModelFromPlusCheckpointTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    _train_run(cls)

  def test_restores_the_moving_average_and_the_statistics(self):
    model = _assert_restores_the_moving_average(self)
    restored = _leaves(nnx.state(model, nnx.Param))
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

  def test_reads_a_config_written_before_the_grids_schema_changed(self):
    with open(
        os.path.join(
            os.path.dirname(self.checkpoints), plus_forecasts.CONFIG_FILE
        )
    ) as f:
      config = yaml.safe_load(f)
    with tempfile.TemporaryDirectory() as directory:
      for grids, dycore in [
          # the demo's grids, as runs at cfe045f wrote them
          (
              {
                  'truncation': 63,
                  'levels': {'n_levels': 32},
                  'dycore': {
                      'longitude_nodes': 190,
                      'latitude_nodes': 95,
                      'truncation': 62,
                  },
              },
              (190, 95),
          ),
          ({'truncation': 63, 'levels': {'n_levels': 32}}, None),
      ]:
        config['model']['grids'] = grids
        with open(
            os.path.join(directory, plus_forecasts.CONFIG_FILE), 'w'
        ) as f:
          yaml.safe_dump(config, f)
        read = plus_forecasts.run_config(
            os.path.join(directory, 'checkpoints')
        ).model.grids
        self.assertEqual(read.model.truncation, 63)
        self.assertEqual(read.levels.n_levels, 32)
        if dycore is None:
          self.assertIsNone(read.dycore)
        else:
          self.assertEqual(
              (read.dycore.longitude_nodes, read.dycore.latitude_nodes), dycore
          )
          self.assertEqual(read.dycore.truncation, 62)

      config['model']['grids'] = {
          'truncation': 63,
          'levels': {'n_levels': 32},
          'dycore': {
              'longitude_nodes': 200,
              'latitude_nodes': 100,
              'truncation': 62,
          },
      }
      with open(os.path.join(directory, plus_forecasts.CONFIG_FILE), 'w') as f:
        yaml.safe_dump(config, f)
      with self.assertRaisesRegex(ValueError, 'not that of any dealiasing'):
        plus_forecasts.run_config(os.path.join(directory, 'checkpoints'))

  def test_reads_time_slices_written_as_lists(self):
    with open(
        os.path.join(
            os.path.dirname(self.checkpoints), plus_forecasts.CONFIG_FILE
        )
    ) as f:
      config = yaml.safe_load(f)
    # as runs before 56530cb wrote them
    config['data']['time_slice'] = ['1979', '2023']
    with tempfile.TemporaryDirectory() as directory:
      with open(os.path.join(directory, plus_forecasts.CONFIG_FILE), 'w') as f:
        yaml.safe_dump(config, f)
      read = plus_forecasts.run_config(os.path.join(directory, 'checkpoints'))
    self.assertEqual(read.data.time_slice, train.TimeSlice('1979', '2023'))

  def test_rollout_observes_the_start_and_each_output_as_stepping_does(self):
    config = plus_forecasts.run_config(self.checkpoints)
    model = plus_forecasts.model_from_plus_checkpoint(
        self.checkpoints, self.step, config
    )
    datasets = config.data.open()
    loader = data_loading.DataLoader(
        datasets,
        parallelism_mesh=parallelism.Mesh(),
        loading_partition_schema='horizontal',
    )
    hour = np.timedelta64(1, 'h')
    outputs = 2
    timedelta = coordinates.TimeDelta(hour * np.arange(outputs + 1))
    specs = train.rollout_specs(
        timedelta, model.inputs_spec, model.forcings_spec, {}, datasets
    )
    first = datasets['era5:pressure'].time.values[0]
    (sample,) = list(
        loader.build_eval_inputs(
            *specs,
            dataset_time_slice=(str(first), str(first + outputs * hour)),
            batch_size_per_device=None,
            time_sample_offset=hour,
            batch_count=1,
        )
    )
    inputs, forcings = sample
    queries = {
        'era5:pressure': {
            'temperature': train._coordinate(  # pylint: disable=protected-access
                datasets['era5:pressure'], 'temperature'
            )
        }
    }
    rng = cx.field(jax.random.key(7))
    initial, later = nnx.jit(
        functools.partial(
            plus_forecasts._rollout,  # pylint: disable=protected-access
            queries=queries,
            steps_per_output=1,
            outputs=outputs,
        )
    )(model, inputs, forcings, rng)

    state = model.initial_state(
        data_loading.sel_init_fields(inputs), forcings, rng
    )
    expected = [model.observe(state, queries, forcings)]
    for _ in range(outputs):
      state = model.step(state, forcings)
      expected.append(model.observe(state, queries, forcings))
    actual = [initial['era5:pressure']['temperature'].data] + list(
        later['era5:pressure']['temperature']
    )
    self.assertLen(actual, outputs + 1)
    for a, e in zip(actual, expected, strict=True):
      np.testing.assert_allclose(
          a, e['era5:pressure']['temperature'].data, rtol=1e-4, atol=1e-3
      )

  def test_refuses_a_step_without_a_checkpoint(self):
    config = plus_forecasts.run_config(self.checkpoints)
    with self.assertRaisesRegex(ValueError, 'no checkpoint of step 12345'):
      plus_forecasts.model_from_plus_checkpoint(self.checkpoints, 12345, config)

  def test_refuses_a_directory_without_a_run_config(self):
    with tempfile.TemporaryDirectory() as directory:
      with self.assertRaisesRegex(FileNotFoundError, 'not a plus training run'):
        plus_forecasts.run_config(os.path.join(directory, 'checkpoints'))


class ModelFromPartlyTrainedCheckpointTest(absltest.TestCase):
  """A run that trains only some parameters (`train.TrainConfig.trainable_parameters`), whose checkpoints hold the
  optimizer state of those alone."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    _train_run(cls, trainable_parameters={'include': ['operators/*']})

  def test_restores_the_moving_average(self):
    _assert_restores_the_moving_average(self)


if __name__ == '__main__':
  absltest.main()
