"""Tests for `training`."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from neuralgcm.plus import model_api
from neuralgcm.plus import terrax_model
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import pytest
from terrax.core import coordinates
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators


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
        # Typed to allow nested evaluators; this stage's loss is not nested.
        loss=stage.loss,  # pyrefly: ignore[bad-argument-type]
        queries_spec=stage.queries_spec,
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=training_test_utils.EMA_NUM_STEPS,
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


class _Clock(model_api.ModelABC[cx.Field]):
  """A model whose state and observations are the hours since initialization."""

  def __init__(self, timestep_hours: int = 1):
    self.timestep_hours = timestep_hours

  @property
  def timestep(self):
    return np.timedelta64(self.timestep_hours, 'h')

  @property
  def inputs_spec(self):
    return {}

  @property
  def forcings_spec(self):
    return {}

  @property
  def initial_forcings_spec(self):
    return {}

  @property
  def observation_forcings_spec(self):
    return {}

  def initial_state(self, inputs, forcings, rng):
    return cx.field(jnp.zeros(()))

  def step(self, state, forcings):
    return state + self.timestep_hours

  def observe(self, state, queries, forcings):
    return {
        key: {name: state for name in query} for key, query in queries.items()
    }

  def shard_state(self, state, mesh):
    return state


def _clock_mean_squared_hours(
    hours_by_key: dict[str, list[int]], timestep_hours: int = 1
):
  """Returns the mean squared error of `_Clock` against twice the target hour.

  A target is twice its hour, so an observation at the hour of its target has
  that hour as its error, and one paired with the target of another hour does
  not.

  Args:
    hours_by_key: Target times of each dataset, in hours.
    timestep_hours: Timestep of the model, in hours.
  """
  batch = cx.SizedAxis('batch', 1)
  inputs = {}
  for key, hours in hours_by_key.items():
    timedelta = coordinates.TimeDelta(
        np.array([0, *hours]) * np.timedelta64(1, 'h')
    )
    values = 2 * np.array([[0, *hours]], np.float32)
    inputs[key] = {'x': cx.field(values, batch, timedelta)}
  evaluator = evaluators.Evaluator(
      metrics={'mse': deterministic_losses.MSE()},
      aggregators={
          'mse': aggregation.Aggregator(
              dims_to_reduce=('ensemble', 'batch'), weight_by=[], scale_by=[]
          )
      },
  )
  evaluation = evaluators.NestedEvaluators(
      {key: evaluator for key in hours_by_key}
  )
  ensemble = training_test_utils.ENSEMBLE
  rng = cx.field(
      jax.random.split(jax.random.key(0), (1, ensemble.size)), batch, ensemble
  )
  (agg_states,) = training.rollout_aggregations(
      _Clock(timestep_hours),
      inputs,
      {},
      rng,
      [evaluation],
      {key: {'x': cx.Scalar()} for key in hours_by_key},
  )
  return {
      key: float(state['mse'].mean_statistics()['SquaredError']['x'].data)
      for key, state in agg_states.items()
  }


class RolloutTargetTimesTest(absltest.TestCase):

  def _assert_close(self, actual, expected):
    self.assertEqual(actual.keys(), expected.keys())
    for key, value in expected.items():
      # Means are float32, of integers that float32 represents exactly.
      np.testing.assert_allclose(actual[key], value, rtol=1e-6, err_msg=key)

  def test_observes_at_target_times(self):
    actual = _clock_mean_squared_hours({'data': [2, 4, 6]})
    self._assert_close(actual, {'data': (4 + 16 + 36) / 3})

  def test_observes_each_dataset_at_its_target_times(self):
    actual = _clock_mean_squared_hours({
        'hourly': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        'six_hourly': [6, 12],
        'three_hourly': [3, 6, 9, 12],
    })
    # Levels of 3, 2 and 2 target times each, so that no order of nesting
    # them but the right one pairs observations with their targets.
    expected = {
        'hourly': sum(h**2 for h in range(1, 13)) / 12,
        'three_hourly': (9 + 36 + 81 + 144) / 4,
        'six_hourly': (36 + 144) / 2,
    }
    self._assert_close(actual, expected)

  def test_datasets_sharing_target_times(self):
    actual = _clock_mean_squared_hours({'a': [3, 6], 'b': [3, 6], 'c': [6]})
    self._assert_close(actual, {'a': 22.5, 'b': 22.5, 'c': 36.0})

  def _raises(self, regex, hours_by_key):
    with self.assertRaisesRegex(ValueError, regex):
      _clock_mean_squared_hours(hours_by_key)

  def test_uneven_targets_raise(self):
    for hours in ([1, 3], [2, 3], [3, 6, 12]):
      with self.subTest(hours=hours):
        self._raises('evenly spaced', {'data': hours})

  def test_targets_between_model_steps_raise(self):
    with self.assertRaisesRegex(ValueError, 'multiple of the model timestep'):
      _clock_mean_squared_hours({'data': [3, 6]}, timestep_hours=2)

  def test_target_times_that_do_not_nest_raise(self):
    for name, hours_by_key in [
        ('spacing not a multiple', {'a': [2, 4, 6], 'b': [3, 6]}),
        ('different ends', {'a': [1, 2], 'b': [2, 4]}),
        ('same spacing, different ends', {'a': [1, 2], 'b': [1, 2, 3]}),
    ]:
      with self.subTest(name):
        self._raises('must nest', hours_by_key)

  def test_no_targets_raise(self):
    self._raises('no targets', {})


class TrainerConfigTest(absltest.TestCase):

  def test_non_positive_ema_num_steps_raises(self):
    with self.assertRaisesRegex(ValueError, 'ema_num_steps'):
      training.Trainer(
          optimizer=optax.sgd(1.0),
          loss=None,  # pyrefly: ignore[bad-argument-type]
          queries_spec={},
          ensemble_axis=training_test_utils.ENSEMBLE,
          ema_num_steps=0,
      )


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
