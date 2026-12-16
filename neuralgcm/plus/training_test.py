"""Tests for `training`."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import numpy as np
import optax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import terrax_model
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import pytest
from terrax.core import coordinates


def _flat(
    state: nnx.State, prefix: tuple[str, ...] = ()
) -> dict[tuple, np.ndarray]:
  """Returns arrays of `state` keyed by path, with `prefix` removed."""
  flat = {}
  for path, value in nnx.to_flat_state(state):
    assert path[: len(prefix)] == prefix, (path, prefix)
    flat[path[len(prefix) :]] = np.asarray(nnx.Variable.get_value(value))
  return flat


class TrainerTest(absltest.TestCase):

  @pytest.mark.slow
  def test_matches_rollout_trainer(self):
    self._assert_matches_rollout_trainer(include_initial_loss=False)

  @pytest.mark.slow
  def test_matches_rollout_trainer_with_initial_loss(self):
    self._assert_matches_rollout_trainer(include_initial_loss=True)

  def _assert_matches_rollout_trainer(self, include_initial_loss):
    model = training_test_utils.tiny_model()
    # Plain gradient descent, so that updates are proportional to gradients.
    optimizer = optax.sgd(1.0)
    adapter = terrax_model.TerraxModel(nnx.clone(model))
    reference = training_test_utils.rollout_trainer(
        adapter,
        self.create_tempdir().full_path,
        include_initial_loss,
        optimizer,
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
        # Typed to allow nested evaluators; this stage's loss is not nested.
        loss=stage.loss,  # pyrefly: ignore[bad-argument-type]
        queries_spec=stage.queries_spec,
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=training_test_utils.EMA_NUM_STEPS,
        include_initial_loss=include_initial_loss,
        random_process_rng_seed=stage.random_process_rng_seed,
    )
    initial_state = trainer.init(model)
    state, loss = trainer.train_step_fn(model)(
        initial_state, step, inputs, forcings
    )
    initial = _flat(initial_state.params)
    params = _flat(state.params)
    ema = _flat(state.ema_params)

    # The losses of other steps, whose ensembles have other keys, differ by
    # 0.1% or more.
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-4)
    self.assertEqual(params.keys(), expected_params.keys())
    self.assertEqual(ema.keys(), expected_ema.keys())

    def updates(flat):
      return np.concatenate([(flat[k] - initial[k]).ravel() for k in initial])

    expected_updates = updates(expected_params)
    self.assertTrue(np.any(expected_updates))
    # The reference runs ensemble members batched, which reorders float32
    # operations. Activations near the kinks of the model's networks amplify
    # that into differences of up to 5% of a parameter's largest update in
    # single elements, and more on some CPUs, so the updates are compared as
    # one vector. Its relative difference is 1.5%; the update of another
    # step, whose ensemble has other keys, differs by 72%.
    for name, actual, expected in [
        ('params', updates(params), expected_updates),
        ('ema', updates(ema), updates(expected_ema)),
    ]:
      with self.subTest(name):
        ratio = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        self.assertLess(ratio, 0.15)

  def test_processes_predictions_and_targets(self):
    model = training_test_utils.tiny_model()
    reference = training_test_utils.rollout_trainer(
        terrax_model.TerraxModel(nnx.clone(model)),
        self.create_tempdir().full_path,
        include_initial_loss=False,
    )
    reference.initialize_experiment()
    train_iter, _, _ = reference.build_train_and_eval_iterators(0)
    inputs, forcings = next(train_iter)
    stage = reference.train_schedule.stages[0]
    processed = []

    def process(datasets):
      processed.append(datasets)
      return datasets

    trainer = training.Trainer(
        optimizer=optax.sgd(1.0),
        loss=stage.loss,
        queries_spec=stage.queries_spec,
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=1,
        include_initial_loss=False,
        process_observations=process,
    )
    # Tracing the step, without compiling it, calls `process` on what is
    # scored: predictions, with an ensemble axis, and targets, without one.
    jax.eval_shape(
        trainer.train_step_fn(model), trainer.init(model), 0, inputs, forcings
    )
    has_ensemble = {
        all(
            'ensemble' in f.dims
            for f in jax.tree.leaves(datasets, is_leaf=cx.is_field)
        )
        for datasets in processed
    }
    self.assertEqual(has_ensemble, {True, False})


class InitialLossTest(absltest.TestCase):

  @pytest.mark.slow
  def test_scores_initial_states_with_mask(self):
    model = training_test_utils.tiny_model()
    reference = training_test_utils.rollout_trainer(
        terrax_model.TerraxModel(nnx.clone(model)),
        self.create_tempdir().full_path,
        include_initial_loss=False,
    )
    train_iter, _, _ = reference.build_train_and_eval_iterators(0)
    inputs, forcings = next(train_iter)
    queries_spec = reference.train_schedule.stages[0].queries_spec
    (key,) = queries_spec
    variables = list(queries_spec[key])
    # The coordinates of the queried variables.
    coords = {
        key: {
            v: cx.coords.compose(
                coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS),
                demo_test_utils.grids().model.lon_lat_grid,
            )
            for v in variables
        }
    }
    self.assertEqual(coords, queries_spec)
    # Rollouts have one target time, which has the same weights as the
    # initial time.
    self.assertLen(training_test_utils.ROLLOUT.deltas, 2)

    def loss(include_initial_loss, masked_at_initial_time):
      evaluator = train.LossConfig(
          targets={
              key: train.TargetsConfig(
                  variables={v: 1.0 for v in variables},
                  masked_at_initial_time=masked_at_initial_time,
              )
          }
      ).build(coords, demo_test_utils.model_data())
      trainer = training.Trainer(
          optimizer=optax.sgd(1.0),
          loss=evaluator,
          queries_spec=queries_spec,
          ensemble_axis=training_test_utils.ENSEMBLE,
          ema_num_steps=1,
          include_initial_loss=include_initial_loss,
      )
      eval_step = trainer.eval_step_fn(model, [evaluator], queries_spec)
      (agg,) = eval_step(trainer.init(model).params, 0, inputs, forcings)
      return float(np.asarray(evaluator.evaluate_total({}, {}, agg).data))

    rollout = loss(False, [])
    self.assertTrue(np.isfinite(rollout))
    # Masked statistics are zero, but their weights count in the mean, so
    # masking every variable at the initial time halves the loss. The
    # rollouts are the same float32 operations, compiled with and without the
    # initial observation, whose fusion changes the loss by rounding, about
    # 1e-7 relatively; not masking, or not counting the weights of the
    # initial time, changes it by a factor of order one.
    np.testing.assert_allclose(loss(True, variables), rollout / 2, rtol=1e-5)
    with self.subTest('unmasked'):
      # The CRPS of two members is at least zero by the triangle inequality,
      # and positive unless every target lies between the two members.
      self.assertGreater(loss(True, []), rollout / 2 * (1 + 1e-5))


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

  def test_no_targets_raise(self):
    empty, _ = self._targets([])
    for targets in ({}, {'data': {}}, empty):
      with self.subTest(targets=targets):
        with self.assertRaisesRegex(ValueError, 'no targets'):
          training._target_timedelta(targets, np.timedelta64(1, 'h'))  # pylint: disable=protected-access


class TrainerConfigTest(absltest.TestCase):

  def test_non_positive_ema_num_steps_raises(self):
    with self.assertRaisesRegex(ValueError, 'ema_num_steps'):
      training.Trainer(
          optimizer=optax.sgd(1.0),
          loss=None,  # pyrefly: ignore[bad-argument-type]
          queries_spec={},
          ensemble_axis=training_test_utils.ENSEMBLE,
          ema_num_steps=0,
          include_initial_loss=False,
      )


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
