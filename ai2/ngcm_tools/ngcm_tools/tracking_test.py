"""Training runs' metrics and record, logged to wandb offline."""

from collections.abc import Sequence
import dataclasses
import json
import os
import pathlib
import shutil
import tempfile
from unittest import mock

from absl.testing import absltest
import fiddle as fdl
from ngcm_tools import beaker
from ngcm_tools import tracking
import numpy as np
from terrax.training import trainer
import wandb

# an evaluation's metrics, without a train step's time
METRICS = trainer.OnlineEvalMetrics(
    train={'loss.total': 0.25},
    eval={'loss.total': 0.5, 'forecast.total': 0.75},
    eval_ema={'loss.total': 0.375},
    seconds_per_evaluation=3.0,
)
REMOTE = 'gs://bucket/run'
# the environment the tests run wandb in
WANDB_OFFLINE = {'WANDB_MODE': 'offline', 'WANDB_SILENT': 'true'}


@dataclasses.dataclass
class _Stepper:
  dt: float
  names: tuple[str, ...]


@dataclasses.dataclass
class _Trainer:
  model: _Stepper
  forcing: _Stepper
  dt: float
  offset: np.timedelta64
  levels: tuple[tuple[int, ...], ...]


def _config() -> fdl.Config[_Trainer]:
  """A config holding one sub-config at two paths, and values of each kind."""
  stepper = fdl.Config(_Stepper, dt=1800.0, names=('temperature', 'salinity'))
  return fdl.Config(
      _Trainer,
      model=stepper,
      forcing=stepper,
      dt=1800.0,
      offset=np.timedelta64(1, 'D'),
      levels=((0, 5), (5, 15)),
  )


def _start(directory: str, source_problems: Sequence[str] = ()) -> wandb.Run:
  """A run of `_config` in `directory`."""
  return tracking.start_run(
      _config(),
      directory,
      entity='entity',
      project='project',
      name='name',
      sources={'neuralgcm': {'commit': 'b' * 40}},
      source_problems=source_problems,
  )


def _temporary_directory(test: absltest.TestCase) -> str:
  """A directory removed when `test` ends."""
  directory = tempfile.TemporaryDirectory()
  test.addCleanup(directory.cleanup)
  return directory.name


class _WandbTestCase(absltest.TestCase):
  """Runs wandb offline, in a temporary directory, for each test."""

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.dict(os.environ, WANDB_OFFLINE))
    self.directory = _temporary_directory(self)


class WandbMetricsSaverTest(_WandbTestCase):

  def test_logs_each_split_under_its_prefix_at_the_trainers_step(self):
    with _start(self.directory) as run:
      tracking.WandbMetricsSaver().save(99, METRICS)
      # beside wandb's own (`_step` and others)
      self.assertEqual(
          {
              key: run.summary[key]
              for key in run.summary.keys()
              if not key.startswith('_')
          },
          {
              tracking.STEP_KEY: 99,
              'train/loss.total': 0.25,
              'eval/loss.total': 0.5,
              'eval/forecast.total': 0.75,
              'eval_ema/loss.total': 0.375,
              'timing/seconds_per_evaluation': 3.0,
          },
      )

  def test_also_saves_the_metrics_as_json_if_given_a_json_saver(self):
    metrics_dir = os.path.join(self.directory, 'metrics')
    saver = tracking.WandbMetricsSaver(
        json_metrics_saver=trainer.JsonMetricsSaver(metrics_dir)
    )
    with _start(self.directory):
      saver.save(99, METRICS)
    written = pathlib.Path(metrics_dir, 'metrics_000099.json').read_text()
    self.assertEqual(json.loads(written)['eval'], METRICS.eval)

  def test_refuses_a_json_saver_without_a_directory(self):
    with self.assertRaisesRegex(ValueError, 'metrics_dir'):
      tracking.WandbMetricsSaver(
          json_metrics_saver=trainer.JsonMetricsSaver(metrics_dir='')
      )

  def test_refuses_without_a_run(self):
    self.assertIsNone(wandb.run)
    with self.assertRaisesRegex(RuntimeError, 'ngcm_tools.launch'):
      tracking.WandbMetricsSaver().save(0, trainer.OnlineEvalMetrics())


class StartRunTest(_WandbTestCase):

  def test_relaunched_into_its_directory_continues_its_run(self):
    with _start(self.directory) as first:
      first_id = first.id
    with _start(self.directory) as relaunched:
      self.assertEqual(relaunched.id, first_id)
    with _start(_temporary_directory(self)) as other:
      self.assertNotEqual(other.id, first_id)

  def test_records_the_config_and_keeps_it_whole_in_a_file(self):
    with _start(self.directory) as run:
      self.assertEqual(run.config['trainer']['dt'], 1800.0)
      written = pathlib.Path(run.dir, tracking.FIDDLE_CONFIG_FILE).read_text()
    # the shared sub-config at each of its paths, the record's once
    self.assertIn('forcing.dt: float = 1800.0', written)

  def test_tags_a_run_whose_record_does_not_rebuild_its_source(self):
    problem = 'this repository has uncommitted changes'
    with _start(self.directory, source_problems=[problem]) as run:
      self.assertEqual(run.tags, (tracking.UNREPRODUCIBLE_TAG,))
      self.assertEqual(run.config['source_problems'], [problem])
    with _start(_temporary_directory(self)) as reproducible:
      self.assertEqual(reproducible.tags, ())

  def test_links_a_run_in_a_beaker_job_to_it(self):
    job = {
        'BEAKER_EXPERIMENT_ID': '01M91J3XSAAK9RFCCM5A4VZR68',
        'BEAKER_JOB_ID': '01M91J3XTB5Q3V8ZK2N7W4HC0E',
    }
    with mock.patch.dict(os.environ, job):
      with _start(self.directory) as run:
        self.assertEqual(run.notes, beaker.experiment_url(job))
        self.assertEqual(dict(run.config['environment']), job)

  def test_is_a_training_job(self):
    with _start(self.directory) as run:
      self.assertEqual(run.job_type, 'training')

  def test_refuses_an_empty_directory(self):
    with self.assertRaisesRegex(ValueError, 'empty'):
      _start('')


class WandbDirectoryTest(absltest.TestCase):

  def test_keeps_a_remote_runs_files_in_wandb_dir_or_a_temporary_one(self):
    local = _temporary_directory(self)
    self.assertEqual(tracking.wandb_directory(local), local)
    with mock.patch.dict(os.environ, {'WANDB_DIR': local}):
      self.assertEqual(tracking.wandb_directory(REMOTE), local)
    with mock.patch.dict(os.environ, {'WANDB_MODE': 'online'}):
      os.environ.pop('WANDB_DIR', None)
      with self.assertNoLogs(level='WARNING'):
        online = tracking.wandb_directory(REMOTE)
    # an offline run's only copy, warned of
    with mock.patch.dict(os.environ, {'WANDB_MODE': 'offline'}):
      os.environ.pop('WANDB_DIR', None)
      with self.assertLogs(level='WARNING') as logs:
        offline = tracking.wandb_directory(REMOTE)
    self.assertIn(offline, logs.output[0])
    for temporary in (online, offline):
      self.addCleanup(shutil.rmtree, temporary)
      self.assertTrue(os.path.isdir(temporary))


class ConfigRecordTest(absltest.TestCase):

  def test_records_each_setting_once_with_shared_configs_at_their_first_path(
      self,
  ):
    self.assertEqual(
        tracking.config_record(_config()),
        {
            'model.dt': 1800.0,
            'model.names': ['temperature', 'salinity'],
            # equal to model.dt, and recorded too
            'dt': 1800.0,
            'offset': repr(np.timedelta64(1, 'D')),
            'levels[0]': [0, 5],
            'levels[1]': [5, 15],
        },
    )


if __name__ == '__main__':
  absltest.main()
