"""Tests of a warm start adding a frozen-core flux operator to a trained run."""

import os
import shutil
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import partial_init_test
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.scripts import make_flux_model_data
import numpy as np
import orbax.checkpoint as ocp
import pytest
import xarray
import yaml

FLUX_KEY = partial_init_test.FLUX_KEY
FLUX_PATTERN = partial_init_test.FLUX_PATTERN
_PREFIX = 'surface_and_toa_flux'


def _flux_data(root: str) -> str:
  """Writes fluxes at the times of the test's data, returning the path."""
  pressure = training_test_utils.training_data()['era5:pressure']
  template = pressure['temperature'].isel(pressure=0, drop=True)
  rng = np.random.default_rng(0)
  fluxes = xarray.Dataset({
      name: template.copy(
          data=(100.0 + 50.0 * rng.standard_normal(template.shape)).astype(
              np.float32
          )
      )
      for name in make_flux_model_data.VARIABLES
  })
  path = os.path.join(root, 'fluxes.nc')
  fluxes.to_netcdf(path)
  return path


def _configs(root: str) -> tuple[dict, dict]:
  """Returns the configs of a source run and of a warm start adding fluxes.

  The source is `train_test`'s run of two one-step stages, of a tiny model
  whose pressure operator and physics share a learned feature module, as the
  demo's do. The warm start adds the flux operator and its loss, starts from
  the source's checkpoint after its second step, and trains only the flux
  operator.
  """
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  config |= {'evals': [], 'wandb': None}
  config['model']['operators'] = partial_init_test._tiny_config()['operators']  # pylint: disable=protected-access
  means = {k: 0.0 for k in make_flux_model_data.VARIABLES}
  stds = {k: 50.0 for k in make_flux_model_data.VARIABLES}
  for name, table in make_flux_model_data.scale_tables(
      means, stds, _PREFIX
  ).items():
    path = os.path.join(root, f'scale_{name}.nc')
    table.to_netcdf(path)
    config['model_data']['scales'][name] = path
  source = config | {'experiment_dir': os.path.join(root, 'source')}

  warm = yaml.safe_load(yaml.safe_dump(config))
  warm['experiment_dir'] = os.path.join(root, 'warm')
  warm['model']['operators'] = partial_init_test._tiny_with_fluxes()[  # pylint: disable=protected-access
      'operators'
  ]
  warm['data']['datasets'][FLUX_KEY] = _flux_data(root)
  warm['loss']['targets'][FLUX_KEY] = {
      'variables': {k: 1.0 for k in make_flux_model_data.VARIABLES},
      'scales': f'{_PREFIX}_loss',
  }
  warm['init_from'] = {
      'checkpoint_dir': os.path.join(source['experiment_dir'], 'checkpoints'),
      'step': 2,
      'reset_optimizer_state': True,
      'new_parameters': [FLUX_PATTERN],
  }
  warm['trainable_parameters'] = {'include': [FLUX_PATTERN]}
  return source, warm


def _run_source(config: dict) -> tuple[training.TrainState, train.Training]:
  """Runs the source, writing its config beside its checkpoints."""
  source = train.TrainConfig.from_dict(config)
  run = source.build()
  # `TrainConfig.run` writes the config a warm start reads, and runs `run`.
  with mock.patch.object(train.TrainConfig, 'build', return_value=run):
    state = source.run()
  return state, run


def _values(state: nnx.State) -> dict[str, list[np.ndarray]]:
  """Returns the arrays of the variables of `state`, by name."""
  return {
      training.variable_name(path): [
          np.asarray(x) for x in jax.device_get(jax.tree.leaves(v.get_value()))
      ]
      for path, v in nnx.to_flat_state(state)
  }


def _is_flux(name: str) -> bool:
  return name.startswith(f'operators/{FLUX_KEY}/')


class FluxesConfigTest(absltest.TestCase):

  def test_config_adds_a_frozen_core_flux_operator(self):
    path = os.path.join(
        os.path.dirname(train.__file__), 'configs', 'pfmix_fluxes_frozen.yaml'
    )
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    operators = config.model.operators
    # The key sorts last, so that the feature modules the operator shares
    # keep the names of the checkpoint's parameters.
    self.assertEqual(max(operators), FLUX_KEY)
    surface = operators['era5:surface'].config
    fluxes = operators[FLUX_KEY].config
    self.assertEqual(operators[FLUX_KEY].type, 'surface')
    self.assertEqual(
        {
            k: v
            for k, v in fluxes.items()
            if k not in ('variables', 'means', 'stds')
        },
        {
            k: v
            for k, v in surface.items()
            if k not in ('variables', 'means', 'stds', 'water_budget')
        },
    )
    self.assertEqual(fluxes['variables'], list(make_flux_model_data.VARIABLES))
    self.assertEqual(
        set(config.loss.targets[FLUX_KEY].variables),
        set(make_flux_model_data.VARIABLES),
    )
    assert config.init_from is not None
    assert config.trainable_parameters is not None
    self.assertTrue(config.init_from.reset_optimizer_state)
    self.assertEqual(config.init_from.new_parameters, [FLUX_PATTERN])
    self.assertEqual(config.trainable_parameters.include, [FLUX_PATTERN])
    self.assertEqual(sum(stage.steps for stage in config.stages), 5000)


class WarmStartTest(absltest.TestCase):

  def assert_bitwise_equal(self, actual, expected, name):
    self.assertEqual(len(actual), len(expected), msg=name)
    for a, e in zip(actual, expected):
      self.assertEqual((a.dtype, a.shape), (e.dtype, e.shape), msg=name)
      self.assertEqual(a.tobytes(), e.tobytes(), msg=name)

  @pytest.mark.slow
  def test_trains_new_operator_on_frozen_source_and_resumes(self):
    root = self.create_tempdir().full_path
    source_dict, warm_dict = _configs(root)
    source_state, source_run = _run_source(source_dict)
    source_params = _values(source_state.ema_params)
    source_statistics = _values(source_run.statistics())
    # The moving average lags the parameters, so a warm start from the
    # parameters would differ.
    self.assertTrue(
        any(
            not np.array_equal(a, e)
            for name, values in _values(source_state.params).items()
            for a, e in zip(values, source_params[name])
        )
    )

    warm = train.TrainConfig.from_dict(warm_dict)
    run = warm.build()
    fresh = _values(nnx.state(run.model, nnx.Param))
    trained = run.run()
    checkpoints = os.path.join(warm.experiment_dir, 'checkpoints')
    statistics = _values(run.statistics())
    flux_names = sorted(n for n in fresh if _is_flux(n))
    self.assertNotEmpty(flux_names)

    with self.subTest('starts_at_step_0'):
      self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])
    for kind, state in [
        ('params', trained.params),
        ('ema_params', trained.ema_params),
    ]:
      values = _values(state)
      self.assertEqual(set(values), set(fresh))
      with self.subTest(f'{kind}_of_the_source_are_bitwise_unchanged'):
        for name, expected in source_params.items():
          self.assert_bitwise_equal(values[name], expected, name)
      with self.subTest(f'{kind}_of_the_flux_operator_trained'):
        for name in flux_names:
          self.assertTrue(all(np.isfinite(x).all() for x in values[name]))
        changed = [
            n
            for n in flux_names
            if any(
                not np.array_equal(a, e) for a, e in zip(values[n], fresh[n])
            )
        ]
        self.assertNotEmpty(changed)
    with self.subTest('statistics_of_the_source_are_bitwise_unchanged'):
      for name, expected in source_statistics.items():
        self.assert_bitwise_equal(statistics[name], expected, name)
    with self.subTest('new_statistics_are_calibrated'):
      counters = nnx.state(
          run.model,
          nnx.All(
              nnx.OfType(nnx_adapter.NORMALIZATION_STATISTICS[0]),
              nnx.filterlib.PathContains(FLUX_KEY),
          ),
      )
      leaves = jax.tree.leaves(counters)
      self.assertNotEmpty(leaves)
      self.assertTrue(all((np.asarray(c) > 0).all() for c in leaves))
      self.assertNotEmpty(set(statistics) - set(source_statistics))
    with self.subTest('checkpoints_record_the_trainable_parameters'):
      with ocp.CheckpointManager(
          checkpoints, options=ocp.CheckpointManagerOptions(read_only=True)
      ) as manager:
        metadata = manager.metadata(2).custom_metadata
      self.assertEqual(metadata['trainable_parameters'], flux_names)

    with self.subTest('resumes_from_its_own_checkpoint'):
      # A preemption after the first step: the run resumes from its own
      # checkpoint of step 1, not from the source, which is gone.
      shutil.rmtree(os.path.join(checkpoints, '2'))
      shutil.rmtree(source_dict['experiment_dir'])
      with mock.patch.object(
          train, 'warm_start_model', side_effect=AssertionError
      ):
        resumed = train.TrainConfig.from_dict(warm_dict).build().run()
      for a, e in zip(
          jax.device_get(jax.tree.leaves(resumed)),
          jax.device_get(jax.tree.leaves(trained)),
          strict=True,
      ):
        np.testing.assert_array_equal(a, e)

  def test_new_parameters_need_reset_optimizer_state(self):
    with self.assertRaisesRegex(ValueError, 'needs reset_optimizer_state'):
      train.InitConfig('x', 1, new_parameters=[FLUX_PATTERN])

  @pytest.mark.slow
  def test_unmatched_new_pattern_raises(self):
    root = self.create_tempdir().full_path
    source_dict, warm_dict = _configs(root)
    _run_source(source_dict)
    warm_dict['init_from']['new_parameters'].append('nothing/*')
    with self.assertRaisesRegex(
        ValueError, "'nothing/\\*' of new_parameters matches no parameter"
    ):
      train.TrainConfig.from_dict(warm_dict).build().run()


if __name__ == '__main__':
  absltest.main()
