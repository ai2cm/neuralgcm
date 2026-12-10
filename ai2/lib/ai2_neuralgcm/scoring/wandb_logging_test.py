"""Scoring runs' scores and record, logged to wandb offline."""

import os
import tempfile
from unittest import mock

from absl.testing import absltest
import numpy as np
from ai2_neuralgcm import beaker
from ai2_neuralgcm import tracking
from ai2_neuralgcm.scoring import fields
from ai2_neuralgcm.scoring import metrics
from ai2_neuralgcm.scoring import scoring_testing as testing
from ai2_neuralgcm.scoring import wandb_logging


def _scores() -> metrics.Scores:
  scores = metrics.Scores(fields.SKILL_FIELDS, fields.BIAS_FIELDS)
  truth = testing.truth(seed=0)
  scores.add(testing.START, testing.ensemble(truth), truth)
  return scores


class _WandbTestCase(absltest.TestCase):
  """Runs wandb offline, in a temporary directory, for each test."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(os.environ, testing.WANDB_OFFLINE))
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.directory = directory.name

  def _start(self, **kwargs):
    return wandb_logging.start_run(
        entity='entity',
        project='project',
        name='demo-step17000',
        group='demo',
        config={
            'step': 17000,
            'n_ensemble_members': 2,
            'sources': {'ai2_neuralgcm': {'commit': 'abc'}},
        },
        output_dir=self.directory,
        **kwargs,
    )


class StartRunTest(_WandbTestCase):

  def test_is_an_inference_job_in_the_training_runs_group(self):
    with self._start() as run:
      self.assertEqual(run.job_type, 'inference')
      self.assertEqual(run.group, 'demo')
      self.assertEqual(run.tags, ())
      self.assertEqual(run.config['step'], 17000)
      self.assertEqual(run.config['sources.ai2_neuralgcm.commit'], 'abc')

  def test_tags_a_reference_model_and_an_unreproducible_source(self):
    with self._start(
        reference=True, source_problems=['uncommitted changes']
    ) as run:
      self.assertEqual(
          run.tags, (wandb_logging.REFERENCE_TAG, tracking.UNREPRODUCIBLE_TAG)
      )
      self.assertEqual(run.config['source_problems'], ['uncommitted changes'])

  def test_links_a_run_in_a_beaker_job_to_it(self):
    job = {
        'BEAKER_EXPERIMENT_ID': '01M9C0VQ4S8RZ1F2X3Y4Z5A6B7',
        'BEAKER_JOB_ID': '01M9C0VQ5T9SA2G3Y4Z5A6B7C8',
    }
    with mock.patch.dict(os.environ, job):
      with self._start() as run:
        self.assertEqual(run.notes, beaker.experiment_url(job))
        self.assertEqual(dict(run.config['environment']), job)

  def test_refuses_an_empty_group(self):
    with self.assertRaisesRegex(ValueError, 'group'):
      wandb_logging.start_run(
          entity='entity',
          project='project',
          name='name',
          group='',
          config={},
          output_dir=self.directory,
      )


class LogScoresTest(_WandbTestCase):

  def test_logs_skill_against_the_forecast_step_with_the_fixed_steps_in_panels(
      self,
  ):
    scores = _scores()
    with self._start() as run:
      with mock.patch.object(run, 'log', wraps=run.log) as log:
        wandb_logging.log_scores(run, scores.skill(), scores.bias_maps())
      summary = {key: run.summary[key] for key in run.summary.keys()}
    history = [call.args[0] for call in log.call_args_list]
    # the last row: the 7-day scores, and a bias map
    self.assertEqual(summary[wandb_logging.STEP_KEY], 28)
    self.assertEqual(summary[wandb_logging.LEAD_KEY], 168)
    np.testing.assert_allclose(
        summary['inference/mean/weighted_rmse/z500'],
        testing.expected_rmse().sel({fields.LEAD_DIM: 168}),
    )
    np.testing.assert_allclose(
        summary['inference/mean/weighted_bias/q850'],
        testing.expected_global_mean_bias().sel({fields.LEAD_DIM: 168}),
    )
    self.assertEqual(
        summary['inference/mean_step_28/bias_map/t2m']['_type'], 'image-file'
    )
    self.assertEqual(
        [row[wandb_logging.STEP_KEY] for row in history], list(range(29))
    )
    for step in wandb_logging.FIXED_STEPS:
      at = {fields.LEAD_DIM: 6 * step}
      # logged in its step's row, not only the summary, so it shows in panels
      row = history[step]
      np.testing.assert_allclose(
          row[f'inference/mean_step_{step}/weighted_rmse/z500'],
          testing.expected_rmse().sel(at),
      )
      np.testing.assert_allclose(
          row[f'inference/mean_step_{step}/weighted_rmse_ensemble_mean/tp6h'],
          testing.expected_ensemble_mean_rmse().sel(at),
      )
      np.testing.assert_allclose(
          row[f'inference/mean_step_{step}/weighted_crps/u200'],
          testing.expected_crps().sel(at),
      )
      np.testing.assert_allclose(
          row[f'inference/mean_step_{step}/weighted_bias/t850'],
          testing.expected_global_mean_bias().sel(at),
      )
    for step in (4, 12, 28):
      self.assertIn(f'inference/mean_step_{step}/bias_map/z500', history[step])

  def test_leaves_out_an_accumulation_at_lead_0(self):
    rows = wandb_logging._rows(_scores().skill())  # pylint: disable=protected-access
    self.assertNotIn('inference/mean/weighted_rmse/tp6h', rows[0])
    self.assertIn('inference/mean/weighted_rmse/z500', rows[0])
    self.assertIn('inference/mean/weighted_rmse/tp6h', rows[1])


class FlattenTest(absltest.TestCase):

  def test_joins_nested_keys_with_dots(self):
    self.assertEqual(
        wandb_logging.flatten({
            'step': 1,
            'sources': {'ai2_neuralgcm': {'commit': 'abc'}},
            'dates': ['x'],
        }),
        {'step': 1, 'sources.ai2_neuralgcm.commit': 'abc', 'dates': ['x']},
    )


class BiasMapImageTest(absltest.TestCase):

  def test_has_a_color_scale_for_each_mapped_field(self):
    self.assertEqual(
        set(wandb_logging.BIAS_COLOR_LIMITS),
        {field.name for field in fields.BIAS_FIELDS},
    )

  def test_captions_the_fields_fixed_limits(self):
    image = wandb_logging.bias_map_image(testing.bias(), 't850', 72)
    self.assertIn('850 hPa temperature time-mean bias (forecast - ERA5), day 3', image._caption)  # pylint: disable=protected-access
    self.assertIn('vmin=-3, vmax=3', image._caption)  # pylint: disable=protected-access


if __name__ == '__main__':
  absltest.main()
