"""Tests of `Trainer` steps: non-finite ones, clipping, cutting data, initializer gradients."""

from absl.testing import absltest
import dacite
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import optax
import pytest
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.training import data_loading
from terrax.training import trainer as terrax_trainer

HOUR = np.timedelta64(1, 'h')
TARGETS = {'era5:pressure': list(demo.CORE_PRESSURE_VARS)}


def _batch(model, hours):
  """Inputs and forcings of a batch of rollouts over `hours` hourly targets."""
  datasets = training_test_utils.training_data()
  timedelta = coordinates.TimeDelta(np.arange(hours + 1) * HOUR)
  inputs_spec, forcings_spec = train.rollout_specs(
      timedelta, model.inputs_spec, model.forcings_spec, TARGETS, datasets
  )
  mesh = terrax_trainer.create_training_mesh(
      terrax_trainer.create_spmd_mesh(1, 1, 1, 1), {'horizontal': {}}
  )
  loader = data_loading.DataLoader(
      datasets, parallelism_mesh=mesh, loading_partition_schema='horizontal'
  )
  data = loader.build_eval_inputs(
      inputs_spec,
      forcings_spec,
      dataset_time_slice=None,
      batch_size_per_device=1,
      time_sample_offset=HOUR,
      batch_count=1,
  )
  return next(iter(data))


# Each update element is the sign of the gradient times twice the float32
# maximum, which overflows to an infinite update where the gradient is not zero.
OVERFLOW = optax.chain(
    optax.scale_by_sign(),
    optax.scale(-float(np.finfo(np.float32).max)),
    optax.scale(2.0),
)


def _trainer(
    datasets,
    skip_non_finite: bool,
    optimizer: optax.GradientTransformation | None = None,
) -> training.Trainer:
  aggregator = aggregation.Aggregator(
      dims_to_reduce=('ensemble', 'batch', 'pressure', 'longitude', 'latitude'),
      weight_by=[],
      scale_by=[],
  )
  loss = evaluators.FlattenedEvaluator(
      evaluators.Evaluator(
          metrics={'crps': probabilistic_losses.CRPS()},
          aggregators={'crps': aggregator},
      )
  )
  return training.Trainer(
      optimizer=optimizer or optax.adam(1e-3),
      loss=loss,
      queries_spec=train._queries_spec(train._target_coords(datasets, TARGETS)),  # pylint: disable=protected-access
      ensemble_axis=training_test_utils.ENSEMBLE,
      ema_num_steps=10,
      skip_non_finite=skip_non_finite,
  )


def _host(tree):
  return jax.device_get(jax.tree.leaves(tree))


# Each test compiles a training step.
@pytest.mark.slow
class SkipNonFiniteTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Shared by the tests, which only read them: building them takes most of
    # a test's time.
    cls.model = training_test_utils.tiny_model()
    cls.datasets = training_test_utils.training_data()
    cls.inputs, cls.forcings = _batch(cls.model, 1)

  def _step(self, inputs, skip_non_finite, optimizer=None):
    trainer = _trainer(self.datasets, skip_non_finite, optimizer)
    initial = trainer.init(self.model)
    state, loss, grad_norm, updated_finite = trainer.train_step_fn(self.model)(
        initial, 0, inputs, self.forcings
    )
    return initial, state, loss, grad_norm, updated_finite

  def _with_nan(self, initial: bool):
    return training_test_utils.with_nan(self.inputs, TARGETS, initial)

  def _assert_unchanged(self, initial, state):
    self.assertEqual(int(initial.skipped_steps), 0)
    self.assertEqual(int(state.skipped_steps), 1)
    for name in ('params', 'opt_state', 'ema_params'):
      with self.subTest(name):
        for before, after in zip(
            _host(getattr(initial, name)),
            _host(getattr(state, name)),
            strict=True,
        ):
          np.testing.assert_array_equal(after, before)

  def test_nan_gradient_leaves_state_unchanged(self):
    # NaN initial conditions make the gradient NaN.
    initial, state, loss, grad_norm, updated_finite = self._step(
        self._with_nan(initial=True), skip_non_finite=True
    )
    self.assertFalse(np.isfinite(loss))
    self.assertFalse(np.isfinite(grad_norm))
    self.assertFalse(updated_finite)
    self._assert_unchanged(initial, state)

  def test_nan_loss_leaves_state_unchanged(self):
    # NaN targets make the loss NaN, but not its gradient.
    initial, state, loss, grad_norm, updated_finite = self._step(
        self._with_nan(initial=False), skip_non_finite=True
    )
    self.assertFalse(np.isfinite(loss))
    self.assertTrue(np.isfinite(grad_norm))
    # The finite gradient makes a finite update, which is skipped all the same.
    self.assertTrue(updated_finite)
    self._assert_unchanged(initial, state)

  def test_nan_gradient_is_applied_without_skipping(self):
    _, state, _, _, _ = self._step(
        self._with_nan(initial=True), skip_non_finite=False
    )
    self.assertEqual(int(state.skipped_steps), 0)
    self.assertFalse(all(np.isfinite(x).all() for x in _host(state.params)))

  def test_overflowing_update_leaves_state_unchanged(self):
    initial, state, loss, grad_norm, updated_finite = self._step(
        self.inputs, skip_non_finite=True, optimizer=OVERFLOW
    )
    self.assertTrue(np.isfinite(loss))
    # A finite gradient with a positive norm has a nonzero element, whose
    # update overflows.
    self.assertTrue(np.isfinite(grad_norm))
    self.assertGreater(float(grad_norm), 0)
    self.assertFalse(updated_finite)
    self._assert_unchanged(initial, state)

  def test_finite_gradient_is_applied(self):
    initial, state, loss, grad_norm, updated_finite = self._step(
        self.inputs, skip_non_finite=True
    )
    self.assertTrue(np.isfinite(loss))
    self.assertGreater(float(grad_norm), 0)
    self.assertTrue(updated_finite)
    self.assertEqual(int(state.skipped_steps), 0)
    self.assertTrue(
        any(
            (before != after).any()
            for before, after in zip(
                _host(initial.params), _host(state.params), strict=True
            )
        )
    )


# Each test compiles training steps.
@pytest.mark.slow
class GradNormTest(absltest.TestCase):

  def test_grad_norm_is_before_clipping(self):
    model = training_test_utils.tiny_model()
    datasets = training_test_utils.training_data()
    inputs, forcings = _batch(model, 1)
    trainer = _trainer(datasets, skip_non_finite=False)
    _, _, unclipped, _ = trainer.train_step_fn(model)(
        trainer.init(model), 0, inputs, forcings
    )
    max_norm = float(unclipped) / 10
    trainer = _trainer(
        datasets,
        skip_non_finite=False,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_norm), optax.sgd(1.0)
        ),
    )
    initial = trainer.init(model)
    state, _, grad_norm, _ = trainer.train_step_fn(model)(
        initial, 0, inputs, forcings
    )
    np.testing.assert_allclose(grad_norm, unclipped, rtol=1e-6)
    # With plain gradient descent at rate 1, the update is the clipped
    # gradient.
    update = optax.global_norm(
        jax.tree.map(lambda a, b: a - b, state.params, initial.params)
    )
    np.testing.assert_allclose(update, max_norm, rtol=1e-4)


def _model_with_learned_initializer():
  """The tiny model, with a learned correction of its assimilation."""
  config = training_test_utils.tiny_model_config()
  config['assimilation_sources']['pressure']['correction'] = {
      'network': training_test_utils.TINY_NETWORK,
      'correction_scales': 'assimilation_correction',
      'features': ['lon_lat'],
  }
  return dacite.from_dict(
      model_lib.ModelConfig, config, config=dacite.Config(strict=True)
  ).build(parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0))


@pytest.mark.slow
class InitializerGradientTest(absltest.TestCase):

  def test_only_steps_without_pushforward_train_the_initializer(self):
    model = _model_with_learned_initializer()
    trainer = _trainer(
        training_test_utils.training_data(),
        skip_non_finite=False,
        optimizer=optax.sgd(1.0),
    )
    initial = trainer.init(model)
    inputs, forcings = _batch(model, 2)

    def changed(pushforward, data_end):
      state, loss, *_ = trainer.train_step_fn(
          model, pushforward, data_end=data_end
      )(initial, 0, inputs, forcings)
      self.assertTrue(np.isfinite(loss))
      flat = {}
      for (path, before), after in zip(
          jax.tree_util.tree_flatten_with_path(initial.params)[0],
          _host(state.params),
      ):
        group = 'initializer' if 'initializer' in str(path) else 'other'
        flat.setdefault(group, []).append(
            bool(np.any(np.asarray(jax.device_get(before)) != after))
        )
      return {group: any(values) for group, values in flat.items()}

    # The pushforward computes the initial state under stop_gradient, so
    # plain gradient descent leaves the initializer's parameters unchanged.
    self.assertEqual(changed(HOUR, None), {'initializer': False, 'other': True})
    # A step without pushforward, on the same data cut to its rollout,
    # trains them.
    self.assertEqual(
        changed(np.timedelta64(0, 's'), HOUR),
        {'initializer': True, 'other': True},
    )


@pytest.mark.slow
class DataEndTest(absltest.TestCase):

  def test_cut_data_scores_the_shorter_rollout(self):
    model = training_test_utils.tiny_model()
    datasets = training_test_utils.training_data()
    trainer = _trainer(
        datasets, skip_non_finite=False, optimizer=optax.sgd(1.0)
    )
    initial = trainer.init(model)
    # A pushforward of 1 h and a rollout of 1 h, on data loaded for 3 h.
    long_inputs, long_forcings = _batch(model, 3)
    short_inputs, short_forcings = _batch(model, 2)
    state, loss, grad_norm, _ = trainer.train_step_fn(
        model, HOUR, data_end=2 * HOUR
    )(initial, 0, long_inputs, long_forcings)
    expected_state, expected_loss, expected_norm, _ = trainer.train_step_fn(
        model, HOUR
    )(initial, 0, short_inputs, short_forcings)
    # Equal on one CPU device; with the tests' 8 CPU devices, XLA compiles
    # the two programs differently, which changes the loss by 0.06% and the
    # gradient's norm by 0.45%, as in `training_pushforward_test`.
    np.testing.assert_allclose(loss, expected_loss, rtol=2e-3)
    np.testing.assert_allclose(grad_norm, expected_norm, rtol=1e-2)
    difference = optax.global_norm(
        jax.tree.map(lambda a, b: a - b, state.params, expected_state.params)
    )
    update = optax.global_norm(
        jax.tree.map(lambda a, b: a - b, expected_state.params, initial.params)
    )
    # The updates differ by 6% (on one device, not at all), as rounding
    # differences near the kinks of the model's networks are amplified, see
    # `training_test`.
    self.assertLess(float(difference), 0.15 * float(update))
    # Without cutting, the 2 h rollout after the pushforward is scored, which
    # changes the loss by 5%.
    _, uncut_loss, *_ = trainer.train_step_fn(model, HOUR)(
        initial, 0, long_inputs, long_forcings
    )
    self.assertGreater(abs(float(uncut_loss) / float(expected_loss) - 1), 0.02)


if __name__ == '__main__':
  absltest.main()
