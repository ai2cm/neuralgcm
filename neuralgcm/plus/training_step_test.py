"""Tests of `Trainer` steps whose loss or gradient is not finite."""

from absl.testing import absltest
import jax
import numpy as np
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import optax
import pytest
from terrax.core import coordinates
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
      random_process_rng_seed=0,
      eval_random_process_rng_seed=0,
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


if __name__ == '__main__':
  absltest.main()
