"""Tests of rematerialization in `training.Trainer`."""

from absl.testing import absltest
from flax import nnx
import jax
import numpy as np
import optax
from neuralgcm.plus import terrax_model
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import pytest


class RematTest(absltest.TestCase):

  @pytest.mark.slow
  def test_policies_keep_updates(self):
    model = training_test_utils.tiny_model()
    reference = training_test_utils.rollout_trainer(
        terrax_model.TerraxModel(nnx.clone(model)),
        self.create_tempdir().full_path,
        include_initial_loss=False,
    )
    train_iter, _, _ = reference.build_train_and_eval_iterators(0)
    inputs, forcings = next(train_iter)
    stage = reference.train_schedule.stages[0]

    def params_after_step(remat):
      trainer = training.Trainer(
          # Plain gradient descent, so that updates are gradients.
          optimizer=optax.sgd(1.0),
          loss=stage.loss,
          queries_spec=stage.queries_spec,
          ensemble_axis=training_test_utils.ENSEMBLE,
          ema_num_steps=training_test_utils.EMA_NUM_STEPS,
          include_initial_loss=False,
          random_process_rng_seed=stage.random_process_rng_seed,
          remat=remat,
      )
      initial = trainer.init(model)
      state, loss = trainer.train_step_fn(model)(initial, 0, inputs, forcings)
      return jax.device_get((initial.params, state.params)), loss

    (initial, expected_params), expected_loss = params_after_step(
        training.RematConfig()
    )

    def assert_update_close(params, expected, initial):
      # Rematerialization recomputes the same operations, but XLA fuses them
      # differently, rounding differently. Updates are sensitive to rounding
      # in the rollout: perturbing inputs by one float32 ulp changes them by
      # up to 14% of a parameter's largest update (median 3.8%), while
      # rematerialization changes them by up to 0.27% (measured). A
      # rematerialization that dropped gradients would change them by order
      # one.
      expected_update = expected - initial
      np.testing.assert_allclose(
          params - initial,
          expected_update,
          rtol=0,
          atol=1e-2 * np.abs(expected_update).max(),
      )

    cases: list[tuple[training.RematPolicy | None, ...]] = [
        ('remat', 'remat', 'remat'),
        ('offload', 'remat', None),
    ]
    for policies in cases:
      with self.subTest(policies=policies):
        (_, params), loss = params_after_step(training.RematConfig(*policies))
        # Losses differ by one float32 rounding, 1e-7 relatively.
        np.testing.assert_allclose(loss, expected_loss, rtol=1e-6)
        jax.tree.map(assert_update_close, params, expected_params, initial)

  def test_invalid_policy_raises(self):
    with self.assertRaisesRegex(ValueError, 'step_policy must be one of'):
      # An invalid policy, which its Literal annotation excludes.
      training.RematConfig(step_policy='recompute')  # pyrefly: ignore[bad-argument-type]


if __name__ == '__main__':
  absltest.main()
