"""Tests for `training`."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import numpy as np
import optax
from neuralgcm.plus import terrax_model
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from terrax.core import coordinates


def _flat(state: nnx.State, prefix: tuple[str, ...] = ()) -> dict:
  """Returns arrays of `state` keyed by path, with `prefix` removed."""
  flat = {}
  for path, value in nnx.to_flat_state(state):
    assert path[: len(prefix)] == prefix, (path, prefix)
    flat[path[len(prefix) :]] = np.asarray(nnx.Variable.get_value(value))
  return flat


class TrainerTest(absltest.TestCase):

  def test_matches_rollout_trainer(self):
    model = training_test_utils.tiny_model()
    # Plain gradient descent, so that updates are proportional to gradients.
    optimizer = optax.sgd(1.0)
    adapter = terrax_model.TerraxModel(nnx.clone(model))
    reference = training_test_utils.rollout_trainer(
        adapter, self.create_tempdir().full_path, optimizer
    )
    _, _, experiment_state = reference.initialize_experiment()
    train_iter, reference_step, _ = reference.build_train_and_eval_iterators(0)
    inputs, forcings = next(train_iter)
    stage = reference.train_schedule.stages[0]
    step = 3
    experiment_state, expected_loss = reference_step(
        experiment_state, step, inputs, forcings
    )
    _, expected_params, expected_ema, _ = experiment_state
    expected_params = _flat(expected_params, ('model',))
    # The trainer's moving average is one `nnx.Param` holding a state.
    expected_ema = _flat(expected_ema['pytree_ema'].get_value(), ('model',))

    trainer = training.Trainer(
        optimizer=optimizer,
        loss=stage.loss,
        queries_spec=stage.queries_spec,
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=training_test_utils.EMA_NUM_STEPS,
        random_process_rng_seed=stage.random_process_rng_seed,
    )
    initial = trainer.init(model)
    state, loss = trainer.train_step_fn(model)(initial, step, inputs, forcings)
    initial = _flat(initial.params)
    params = _flat(state.params)
    ema = _flat(state.ema_params)

    # The losses of other steps, whose ensembles have other keys, differ by
    # 0.1% or more.
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-4)
    self.assertEqual(params.keys(), expected_params.keys())
    self.assertEqual(ema.keys(), expected_ema.keys())
    self.assertTrue(
        any(np.any(expected_params[k] != initial[k]) for k in initial)
    )
    for path in initial:
      with self.subTest(path='/'.join(map(str, path))):
        expected_update = expected_params[path] - initial[path]
        # The reference runs ensemble members batched, which reorders float32
        # operations: updates differ by up to 5% of a parameter's largest
        # update.
        atol = 0.1 * np.abs(expected_update).max()
        np.testing.assert_allclose(
            params[path] - initial[path], expected_update, rtol=0, atol=atol
        )
        expected_ema_update = expected_ema[path] - initial[path]
        np.testing.assert_allclose(
            ema[path] - initial[path],
            expected_ema_update,
            rtol=0,
            atol=0.1 * np.abs(expected_ema_update).max(),
        )


class TargetTimedeltaTest(absltest.TestCase):

  def _targets(self, hours):
    timedelta = coordinates.TimeDelta(np.array(hours) * np.timedelta64(1, 'h'))
    return {'data': {'x': cx.field(np.zeros(len(hours)), timedelta)}}, timedelta

  def test_steps_between_targets(self):
    targets, timedelta = self._targets([2, 4, 6])
    actual = training._target_timedelta(targets, np.timedelta64(1, 'h'))  # pylint: disable=protected-access
    self.assertEqual(actual, (timedelta, 2))

  def test_uneven_targets_raise(self):
    for hours in ([1, 3], [2, 3], [3, 6]):
      with self.subTest(hours=hours):
        targets, _ = self._targets(hours)
        with self.assertRaisesRegex(ValueError, 'evenly spaced'):
          training._target_timedelta(targets, np.timedelta64(2, 'h'))  # pylint: disable=protected-access


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
