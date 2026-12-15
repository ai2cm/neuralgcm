"""Tests of training runs with steps whose loss or gradient is not finite."""

import dataclasses
import os

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training_test_utils
import orbax.checkpoint as ocp
import pytest
import yaml

# The step of each run whose batch has NaN values.
NAN_STEP = 1


def _run(root: str, name: str, initial: bool, **changes) -> train.Training:
  """Returns a run of three steps whose step `NAN_STEP` is not finite.

  Args:
    root: Directory of the data and of experiment directories.
    name: Name of the experiment directory.
    initial: Whether the gradient of the step is NaN, as well as its loss,
      see `training_test_utils.with_nan`.
    **changes: Changes to the config of `train_test`.
  """
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  config |= {
      'experiment_dir': os.path.join(root, name),
      'evals': [],
      'wandb': None,
      'stages': [{'steps': 3, 'rollout': '2h'}],
      'checkpoint_every': 1,
  } | changes
  run = train.TrainConfig.from_dict(config).build()

  def batches(timedelta):
    for step, (inputs, forcings) in enumerate(run.batches(timedelta)):
      if step == NAN_STEP:
        inputs = training_test_utils.with_nan(
            inputs, ['era5:pressure'], initial
        )
      yield inputs, forcings

  return dataclasses.replace(run, batches=batches)


def _saved_steps(run: train.Training) -> list[str]:
  return sorted(os.listdir(run.checkpoint_dir))


class FiniteCheckTest(absltest.TestCase):

  def _check(self, *steps):
    check = train._FiniteCheck()  # pylint: disable=protected-access
    for step, (loss, grad_norm) in enumerate(steps):
      check.record(step, jnp.asarray(loss), jnp.asarray(grad_norm))
    check.check()

  def test_passes_finite_steps(self):
    self._check((1.0, 2.0), (3.0, 4.0))

  def test_passes_without_steps(self):
    self._check()

  def test_raises_for_the_first_non_finite_step(self):
    cases = {
        'loss': (np.nan, 2.0),
        'gradient': (1.0, np.inf),
        'both': (-np.inf, np.nan),
    }
    for name, values in cases.items():
      with self.subTest(name):
        # Later steps, finite or not, do not hide or replace the first.
        with self.assertRaisesRegex(train.NonFiniteLossError, 'step 1 '):
          self._check((1.0, 2.0), values, (3.0, 4.0), (np.nan, np.nan))


# Each test trains a model, which takes about as long as `train_test`'s slow
# run.
@pytest.mark.slow
class NonFiniteTrainingTest(absltest.TestCase):

  def test_stops_before_saving_a_non_finite_state(self):
    root = self.create_tempdir().full_path
    # The loss is not logged before the run ends, so that the checkpoint
    # after the step is what finds it.
    run = _run(root, 'gradient', initial=True, log_every=10)
    with self.assertRaisesRegex(
        train.NonFiniteLossError, f'step {NAN_STEP} has loss nan'
    ):
      run.run()
    # Only the state before the step was saved.
    self.assertEqual(_saved_steps(run), [str(NAN_STEP)])

  def test_stops_on_a_non_finite_loss_with_finite_gradient(self):
    root = self.create_tempdir().full_path
    run = _run(root, 'loss', initial=False, log_every=1)
    with self.assertRaisesRegex(
        train.NonFiniteLossError, f'step {NAN_STEP} has loss nan'
    ):
      run.run()
    self.assertEqual(_saved_steps(run), [str(NAN_STEP)])

  def test_skips_non_finite_steps_if_asked(self):
    root = self.create_tempdir().full_path
    run = _run(
        root,
        'skip',
        initial=True,
        log_every=1,
        optimizer={'skip_non_finite': True},
    )
    state = run.run()
    self.assertEqual(int(state.skipped_steps), 1)
    for leaf in jax.device_get(jax.tree.leaves(state)):
      self.assertTrue(np.isfinite(leaf).all())
    self.assertEqual(_saved_steps(run), ['2', '3'])

    with self.subTest('resumes_with_skipped_steps'):
      resumed = dataclasses.replace(run, calibrate=None).run()
      self.assertEqual(int(resumed.skipped_steps), 1)

    def legacy(leaves):
      """Returns the run with a checkpoint of `leaves` after its last step."""
      path = self.create_tempdir().full_path
      with ocp.CheckpointManager(path) as checkpoints:
        checkpoints.save(3, args=ocp.args.StandardSave(leaves))
        checkpoints.wait_until_finished()
      return dataclasses.replace(run, checkpoint_dir=path)

    with self.subTest('restores_checkpoints_without_skipped_steps'):
      leaves = jax.device_get(jax.tree.leaves((state, run.statistics())))
      # Leaves of the training state, then of the statistics; the state's
      # last leaf is `skipped_steps`.
      del leaves[len(jax.tree.leaves(state)) - 1]
      restored = legacy(leaves).run()
      self.assertEqual(int(restored.skipped_steps), 0)
      for name in ('params', 'opt_state', 'ema_params'):
        for actual, expected in zip(
            jax.device_get(jax.tree.leaves(getattr(restored, name))),
            jax.device_get(jax.tree.leaves(getattr(state, name))),
            strict=True,
        ):
          np.testing.assert_array_equal(actual, expected)

    with self.subTest('raises_for_other_checkpoints'):
      with self.assertRaisesRegex(ValueError, 'has 1 arrays'):
        legacy([np.zeros(2)]).run()


if __name__ == '__main__':
  absltest.main()
