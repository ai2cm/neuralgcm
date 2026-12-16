"""Tests that evaluations of `train` match those of terrax's trainer."""

import dataclasses

from absl.testing import absltest
from flax import nnx
import numpy as np
from neuralgcm.plus import terrax_model
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import pytest


def _metrics_evaluator():
  """Metrics at 500 hPa two hours ahead, of every queried variable."""
  return train.EvalMetricsConfig(
      # Variables only choose the queries of `train`, which this test takes
      # from the reference instead.
      variables=['temperature'],
      levels=[500],
      lead_times_in_hours=[2],
  ).build()


class EvaluationTest(absltest.TestCase):

  @pytest.mark.slow
  def test_matches_rollout_trainer(self):
    self._assert_matches_rollout_trainer(include_initial_loss=False)

  @pytest.mark.slow
  def test_matches_rollout_trainer_with_initial_loss(self):
    self._assert_matches_rollout_trainer(include_initial_loss=True)

  def _assert_matches_rollout_trainer(self, include_initial_loss):
    model = training_test_utils.tiny_model()
    adapter = terrax_model.TerraxModel(nnx.clone(model))
    reference = training_test_utils.rollout_trainer(
        adapter, self.create_tempdir().full_path, include_initial_loss
    )
    stage = reference.train_schedule.stages[0]
    (eval_schema,) = reference.eval_schedule.stages
    eval_schema = dataclasses.replace(
        eval_schema,
        metrics_evaluator=train.evaluators.NestedEvaluators(
            {'era5:pressure': _metrics_evaluator()},
            default_evaluator=train.evaluators.Evaluator.empty(),
        ),
        num_batches=1,
    )
    # The trainer chooses its most frequent evaluation, whose batches the loss
    # is evaluated on, when it is constructed.
    reference.eval_schedule = dataclasses.replace(
        reference.eval_schedule, stages=[eval_schema]
    )
    reference.frequent_eval_stage = eval_schema
    _, _, experiment_state = reference.initialize_experiment()
    _, _, evaluation_fns = reference.build_train_and_eval_iterators(0)
    # The loss, evaluated as often as the most frequent evaluation, and then
    # the evaluations of the schedule.
    expected_loss, expected_metrics = [
        evaluate(experiment_state) for _, evaluate in evaluation_fns
    ]

    loader = reference.data_loader
    assert loader.parallelism_mesh is not None
    plus_trainer = training.Trainer(
        optimizer=training_test_utils.DEMO_OPTIMIZER,
        loss=stage.loss,
        queries_spec=stage.queries_spec,
        ensemble_axis=training_test_utils.ENSEMBLE,
        ema_num_steps=training_test_utils.EMA_NUM_STEPS,
        include_initial_loss=include_initial_loss,
        random_process_rng_seed=stage.random_process_rng_seed,
        mesh=loader.parallelism_mesh,
    )
    state = plus_trainer.init(model)

    def evaluation(name, metrics, loss, schema):
      def data():
        return loader.build_eval_inputs(
            schema.inputs_spec,
            schema.dynamic_inputs_spec,
            dataset_time_slice=None,
            batch_size_per_device=schema.batch_size_per_device,
            time_sample_offset=schema.time_sample_offset,
            batch_count=1,
            balance_diurnal_cycle=True,
        )

      evaluated = [e for e in (metrics, loss) if e is not None]
      return train._Evaluation(
          name=name,
          cadence=1,
          metrics=metrics,
          loss=loss,
          step_fn=plus_trainer.eval_step_fn(
              model, evaluated, schema.queries_spec
          ),
          train_data=data(),
          eval_data=data(),
      )

    actual_loss = evaluation('loss', None, stage.loss, stage).evaluate(state)
    actual_metrics = evaluation(
        'eval', eval_schema.metrics_evaluator, None, eval_schema
    ).evaluate(state)

    for name, actual, expected in [
        ('loss', actual_loss, expected_loss),
        ('eval', actual_metrics, expected_metrics),
    ]:
      for split in ['train', 'eval', 'eval_ema']:
        with self.subTest(evaluation=name, split=split):
          actual_values = getattr(actual, split)
          expected_values = getattr(expected, split)
          self.assertNotEmpty(expected_values)
          self.assertEqual(actual_values.keys(), expected_values.keys())
          for key, value in expected_values.items():
            self.assertTrue(np.isfinite(value), key)
            # The reference runs ensemble members batched, which reorders
            # float32 operations: values differ by up to 2.0e-5 relatively,
            # the most in spread-skill ratios.
            np.testing.assert_allclose(
                actual_values[key], value, rtol=5e-5, err_msg=key
            )
    self.assertIn(
        'eval.era5:pressure.crps_P500_2h/temperature',
        expected_metrics.eval,
    )
    self.assertIn('loss.total', expected_loss.eval)


if __name__ == '__main__':
  absltest.main()
