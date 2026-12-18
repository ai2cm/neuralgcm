"""Tests of starting training from another run's checkpoint, and of ramps."""

import os
from unittest import mock

from absl.testing import absltest
import jax
import numpy as np
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training
import orbax.checkpoint as ocp
import pytest
import yaml

HOUR = np.timedelta64(1, 'h')


def _config(root: str, **changes) -> dict:
  """Returns the config of `train_test`, without evaluations or wandb.

  The data and config are written to `root` once: with netCDF4, rewriting a
  data file that an earlier run in the same test still holds open fails.
  """
  path = os.path.join(root, 'config.yaml')
  if not os.path.exists(path):
    path = train_test._write_config(root)  # pylint: disable=protected-access
  with open(path) as f:
    config = yaml.safe_load(f)
  return config | {'evals': [], 'wandb': None} | changes


def _assert_equal(actual, expected):
  for a, e in zip(
      jax.device_get(jax.tree.leaves(actual)),
      jax.device_get(jax.tree.leaves(expected)),
      strict=True,
  ):
    np.testing.assert_array_equal(a, e)


# Each test trains.
@pytest.mark.slow
class InitFromTest(absltest.TestCase):

  def test_starts_from_another_runs_checkpoint(self):
    root = self.create_tempdir().full_path
    source = train.TrainConfig.from_dict(
        _config(root, experiment_dir=os.path.join(root, 'source'))
    )
    source_run = source.build()
    trained = source_run.run()
    source_checkpoints = os.path.join(source.experiment_dir, 'checkpoints')

    def run(name, init_from):
      config = train.TrainConfig.from_dict(
          _config(
              root,
              experiment_dir=os.path.join(root, name),
              init_from=init_from,
          )
      )
      run = config.build()
      # The statistics come from the checkpoint, not from calibration.
      with mock.patch.object(
          train.CalibrationConfig, 'calibrate', side_effect=AssertionError
      ):
        state = run.run()
      return state, os.path.join(config.experiment_dir, 'checkpoints'), run

    # The second stage, from the source's checkpoint after the first, ends
    # where the source does.
    init_from = {'checkpoint_dir': source_checkpoints, 'step': 1}
    state, checkpoints, run_from = run('new', init_from)
    _assert_equal(state, trained)
    self.assertEqual(int(state.skipped_steps), 0)
    # Its first checkpoint is after its first step.
    self.assertEqual(os.listdir(checkpoints), ['2'])
    _assert_equal(run_from.statistics(), source_run.statistics())

    with self.subTest('resumes_from_its_own_checkpoint'):
      # The run's own checkpoint wins: the missing source is not read.
      missing = {'checkpoint_dir': os.path.join(root, 'missing'), 'step': 1}
      state, _, _ = run('new', missing)
      _assert_equal(state, trained)
      self.assertFalse(os.path.exists(missing['checkpoint_dir']))

    with self.subTest('restores_checkpoints_without_skipped_steps'):
      legacy = os.path.join(root, 'legacy')
      with ocp.CheckpointManager(
          source_checkpoints,
          options=ocp.CheckpointManagerOptions(read_only=True),
      ) as checkpoints:
        leaves = checkpoints.restore(1, args=ocp.args.StandardRestore())
      # Leaves of the training state, then of the statistics; the state's
      # last leaf is `skipped_steps`.
      state_leaves = len(jax.tree.leaves(trained))
      del leaves[state_leaves - 1]
      with ocp.CheckpointManager(legacy) as checkpoints:
        checkpoints.save(1, args=ocp.args.StandardSave(leaves))
        checkpoints.wait_until_finished()
      state, _, _ = run('from_legacy', {'checkpoint_dir': legacy, 'step': 1})
      _assert_equal(state, trained)

    with self.subTest('raises_for_other_checkpoints'):
      other = os.path.join(root, 'other')
      with ocp.CheckpointManager(other) as checkpoints:
        checkpoints.save(1, args=ocp.args.StandardSave([np.zeros(2)]))
        checkpoints.wait_until_finished()
      with self.assertRaisesRegex(ValueError, 'has 1 arrays'):
        run('from_other', {'checkpoint_dir': other, 'step': 1})


@pytest.mark.slow
class RampTest(absltest.TestCase):

  def test_ramps_pushforward_on_cut_data(self):
    root = self.create_tempdir().full_path
    config = train.TrainConfig.from_dict(
        _config(
            root,
            stages=[
                {'steps': 1, 'rollout': '1h', 'target_interval': '1h'},
                {
                    'steps': 3,
                    'rollout': '1h',
                    'target_interval': '1h',
                    'pushforward': '2h',
                    'pushforward_ramp_steps': 2,
                    'pushforward_probability': 1.0,
                },
            ],
            wandb={'project': 'test'},
        )
    )
    calls = []
    train_step_fn = training.Trainer.train_step_fn

    def recorded(trainer, model, pushforward=np.timedelta64(0, 's'), **kw):
      calls.append((pushforward // HOUR, kw.get('data_end')))
      return train_step_fn(trainer, model, pushforward, **kw)

    with (
        mock.patch.object(training.Trainer, 'train_step_fn', recorded),
        mock.patch.object(train.wandb, 'init') as wandb_init,
    ):
      trained = config.build().run()
    # One training step per pushforward: none in the first stage, then 0 h
    # and 1 h on data cut to them plus the 1 h rollout, then the full 2 h.
    self.assertEqual(
        calls, [(0, None), (0, 1 * HOUR), (1, 2 * HOUR), (2, None)]
    )
    self.assertTrue(
        all(
            np.isfinite(x).all()
            for x in jax.device_get(jax.tree.leaves(trained.params))
        )
    )
    logged = [c.args[0] for c in wandb_init.return_value.log.call_args_list]
    self.assertLen(logged, 4)
    for values in logged:
      self.assertCountEqual(
          values, ['loss', 'grad_norm', 'skipped_steps', 'pushforward_hours']
      )
      self.assertTrue(np.isfinite(values['grad_norm']))
      self.assertEqual(values['skipped_steps'], 0)
    self.assertEqual(
        [values['pushforward_hours'] for values in logged], [0, 0, 1, 2]
    )

  def test_mixes_steps_with_and_without_pushforward(self):
    root = self.create_tempdir().full_path
    config = train.TrainConfig.from_dict(
        _config(
            root,
            stages=[
                {'steps': 1, 'rollout': '1h', 'target_interval': '1h'},
                {
                    'steps': 8,
                    'rollout': '1h',
                    'target_interval': '1h',
                    'pushforward': '2h',
                },
            ],
            wandb={'project': 'test'},
        )
    )
    calls = []
    train_step_fn = training.Trainer.train_step_fn

    def recorded(trainer, model, pushforward=np.timedelta64(0, 's'), **kw):
      calls.append((pushforward // HOUR, kw.get('data_end')))
      return train_step_fn(trainer, model, pushforward, **kw)

    with (
        mock.patch.object(training.Trainer, 'train_step_fn', recorded),
        mock.patch.object(train.wandb, 'init') as wandb_init,
    ):
      config.build().run()
    logged = [c.args[0] for c in wandb_init.return_value.log.call_args_list]
    hours = [values['pushforward_hours'] for values in logged[1:]]
    # The default probability 0.5 draws each step's pushforward; the draws of
    # seed 0 give both, each compiled once, the one without on data cut to
    # the rollout.
    self.assertCountEqual(set(hours), [0, 2])
    stage = config.stages[1].build()
    self.assertEqual(
        hours,
        [
            stage.step_pushforward(k, k - 1, config.seed) // HOUR
            for k in range(1, 9)
        ],
    )
    self.assertCountEqual(calls, [(0, None), (2, None), (0, 1 * HOUR)])


if __name__ == '__main__':
  absltest.main()
