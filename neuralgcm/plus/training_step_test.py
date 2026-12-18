"""Tests of `Trainer` steps: skipping non-finite ones, cutting data, initializer gradients."""

from absl.testing import absltest
import coordax as cx
import dacite
from flax import nnx
import jax
import numpy as np
import optax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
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


def _trainer(datasets, **kwargs) -> training.Trainer:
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
      optimizer=kwargs.pop('optimizer', optax.adam(1e-3)),
      loss=loss,
      queries_spec=train._queries_spec(train._target_coords(datasets, TARGETS)),  # pylint: disable=protected-access
      ensemble_axis=training_test_utils.ENSEMBLE,
      ema_num_steps=10,
      trainable_parameters=kwargs.pop('trainable_parameters', nnx.Param),
      **kwargs,
  )


def _with_nan(inputs, initial: bool):
  """Returns `inputs` with NaN targets, and NaN initial values if `initial`."""

  def replace(field):
    if 'timedelta' not in field.dims:
      return field
    deltas = cx.coords.extract(field.coordinate, coordinates.TimeDelta).deltas
    axis = list(field.dims).index('timedelta')
    shape = [1] * field.ndim
    shape[axis] = -1
    masked = deltas >= np.timedelta64(0, 's') if initial else deltas > 0
    masked = masked.reshape(shape)
    return cx.field(np.where(masked, np.nan, field.data), field.coordinate)

  return {
      key: (
          {
              name: replace(f) if name != 'time' else f
              for name, f in values.items()
          }
          if key in TARGETS
          else values
      )
      for key, values in inputs.items()
  }


def _host(tree):
  return jax.device_get(jax.tree.leaves(tree))


class SkipNonFiniteTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.model = training_test_utils.tiny_model()
    cls.datasets = training_test_utils.training_data()
    cls.inputs, cls.forcings = _batch(cls.model, 1)

  def _step(self, inputs, skip_non_finite):
    trainer = _trainer(self.datasets, skip_non_finite=skip_non_finite)
    initial = trainer.init(self.model)
    state, loss, grad_norm = trainer.train_step_fn(self.model)(
        initial, 0, inputs, self.forcings
    )
    return initial, state, loss, grad_norm

  def _assert_unchanged(self, initial, state):
    self.assertEqual(int(initial.skipped_steps), 0)
    self.assertEqual(int(state.skipped_steps), 1)
    for name in ('params', 'opt_state', 'ema_params'):
      with self.subTest(name):
        for before, after in zip(
            _host(getattr(initial, name)), _host(getattr(state, name))
        ):
          np.testing.assert_array_equal(after, before)

  def test_nan_gradient_leaves_state_unchanged(self):
    # NaN initial conditions make the gradient NaN.
    initial, state, loss, grad_norm = self._step(
        _with_nan(self.inputs, initial=True), skip_non_finite=True
    )
    self.assertFalse(np.isfinite(loss))
    self.assertFalse(np.isfinite(grad_norm))
    self._assert_unchanged(initial, state)

  def test_nan_loss_leaves_state_unchanged(self):
    # NaN targets make the loss NaN, but not its gradient.
    initial, state, loss, grad_norm = self._step(
        _with_nan(self.inputs, initial=False), skip_non_finite=True
    )
    self.assertFalse(np.isfinite(loss))
    self.assertTrue(np.isfinite(grad_norm))
    self._assert_unchanged(initial, state)

  def test_nan_gradient_is_applied_without_skipping(self):
    _, state, _, _ = self._step(
        _with_nan(self.inputs, initial=True), skip_non_finite=False
    )
    self.assertEqual(int(state.skipped_steps), 0)
    self.assertFalse(all(np.isfinite(x).all() for x in _host(state.params)))

  def test_finite_gradient_is_applied(self):
    initial, state, loss, grad_norm = self._step(
        self.inputs, skip_non_finite=True
    )
    self.assertTrue(np.isfinite(loss))
    self.assertGreater(float(grad_norm), 0)
    self.assertEqual(int(state.skipped_steps), 0)
    self.assertTrue(
        any(
            (before != after).any()
            for before, after in zip(_host(initial.params), _host(state.params))
        )
    )

  def test_grad_norm_is_before_clipping(self):
    _, _, _, unclipped = self._step(self.inputs, skip_non_finite=True)
    max_norm = float(unclipped) / 10
    trainer = _trainer(
        self.datasets,
        optimizer=optax.chain(
            optax.clip_by_global_norm(max_norm), optax.sgd(1.0)
        ),
    )
    initial = trainer.init(self.model)
    state, _, grad_norm = trainer.train_step_fn(self.model)(
        initial, 0, self.inputs, self.forcings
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


class InitializerGradientTest(absltest.TestCase):

  def test_only_steps_without_pushforward_train_the_initializer(self):
    model = _model_with_learned_initializer()
    trainer = _trainer(
        training_test_utils.training_data(), optimizer=optax.sgd(1.0)
    )
    initial = trainer.init(model)
    inputs, forcings = _batch(model, 2)

    def changed(pushforward, data_end):
      state, loss, _ = trainer.train_step_fn(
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


class DataEndTest(absltest.TestCase):

  def test_cut_data_scores_the_shorter_rollout(self):
    model = training_test_utils.tiny_model()
    datasets = training_test_utils.training_data()
    trainer = _trainer(datasets, optimizer=optax.sgd(1.0))
    initial = trainer.init(model)
    # A pushforward of 1 h and a rollout of 1 h, on data loaded for 3 h.
    long_inputs, long_forcings = _batch(model, 3)
    short_inputs, short_forcings = _batch(model, 2)
    state, loss, grad_norm = trainer.train_step_fn(
        model, HOUR, data_end=2 * HOUR
    )(initial, 0, long_inputs, long_forcings)
    expected_state, expected_loss, expected_norm = trainer.train_step_fn(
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
    _, uncut_loss, _ = trainer.train_step_fn(model, HOUR)(
        initial, 0, long_inputs, long_forcings
    )
    self.assertGreater(abs(float(uncut_loss) / float(expected_loss) - 1), 0.02)


if __name__ == '__main__':
  absltest.main()
