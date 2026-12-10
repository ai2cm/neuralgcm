"""The beaker job a wandb run runs in, recorded on the run."""

import os
import tempfile
from unittest import mock

from absl.testing import absltest
from ai2_neuralgcm import beaker
from ai2_neuralgcm.scoring import scoring_testing
import wandb

EXPERIMENT_ID = '01M91J3XSAAK9RFCCM5A4VZR68'
# a beaker job's variables, and one that is not among those recorded
JOB = {
    'BEAKER_EXPERIMENT_ID': EXPERIMENT_ID,
    'BEAKER_JOB_ID': '01M91J3XTB5Q3V8ZK2N7W4HC0E',
    'BEAKER_WORKLOAD_ID': '01M91J3XSB0Y6R2D9F1G8P5KQ3',
    'BEAKER_NODE_HOSTNAME': 'jupiter-cs-aus-123.reviz.ai2.in',
    'GANTRY_TASK_NAME': 'main',
}
PAGE = f'https://beaker.org/ex/{EXPERIMENT_ID}'
OTHER_PAGE = 'https://beaker.org/ex/01M92BA211TABN3XC2Y50YBRXX'


class EnvironmentTest(absltest.TestCase):

  def test_records_the_jobs_identifiers_only(self):
    self.assertEqual(
        beaker.environment(JOB),
        {name: JOB[name] for name in beaker.ENVIRONMENT_VARIABLES},
    )
    self.assertNotIn('GANTRY_TASK_NAME', beaker.environment(JOB))

  def test_is_empty_outside_beaker(self):
    self.assertEqual(beaker.environment({'HOME': '/root'}), {})


class ExperimentUrlTest(absltest.TestCase):

  def test_is_the_experiments_page(self):
    self.assertEqual(beaker.experiment_url(JOB), PAGE)

  def test_is_none_outside_beaker(self):
    self.assertIsNone(beaker.experiment_url({}))
    self.assertIsNone(beaker.experiment_url({'BEAKER_EXPERIMENT_ID': ''}))


class RunNotesTest(absltest.TestCase):

  def test_a_run_without_notes_gets_the_experiments_page(self):
    self.assertEqual(beaker.run_notes(None, PAGE), PAGE)
    self.assertEqual(beaker.run_notes('', PAGE), PAGE)

  def test_a_run_resumed_in_its_experiment_keeps_its_notes(self):
    self.assertEqual(beaker.run_notes(PAGE, PAGE), PAGE)

  def test_a_run_resumed_in_a_new_experiment_lists_both(self):
    self.assertEqual(
        beaker.run_notes(OTHER_PAGE, PAGE), f'{OTHER_PAGE}\n{PAGE}'
    )

  def test_keeps_notes_written_by_hand(self):
    for notes in ('lr 5e-4, no clipping', f'{OTHER_PAGE}\nrerun after NaN'):
      self.assertEqual(beaker.run_notes(notes, PAGE), notes)

  def test_leaves_the_notes_outside_beaker(self):
    notes = 'from WANDB_NOTES'
    self.assertEqual(beaker.run_notes(notes, None), notes)
    self.assertIsNone(beaker.run_notes(None, None))


class RecordJobTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.dict(os.environ, scoring_testing.WANDB_OFFLINE)
    )
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.directory = directory.name

  def _run(self, notes: str | None = None) -> wandb.Run:
    return wandb.init(project='project', dir=self.directory, notes=notes)

  def test_gives_a_new_run_the_experiments_page(self):
    with self._run() as run:
      beaker.record_job(run, JOB)
      self.assertEqual(run.notes, PAGE)

  def test_keeps_a_runs_notes_written_by_hand(self):
    with self._run('lr 5e-4, no clipping') as run:
      with self.assertLogs(level='WARNING') as logs:
        beaker.record_job(run, JOB)
      self.assertEqual(run.notes, 'lr 5e-4, no clipping')
    self.assertIn(PAGE, '\n'.join(logs.output))

  def test_leaves_a_run_outside_beaker_as_it_is(self):
    with self._run() as run:
      beaker.record_job(run, {})
      self.assertFalse(run.notes)


if __name__ == '__main__':
  absltest.main()
