"""The launcher's refusal of unreproducible runs, and where JSON metrics go."""

from unittest import mock

from absl.testing import absltest
import fiddle as fdl
from neuralgcm.training import rollout_training
from ngcm_tools import launch
from ngcm_tools import provenance
from ngcm_tools import tracking
from terrax.training import trainer

RUN = '/runs/run'


def _config(
    json_metrics_saver: fdl.Config[trainer.JsonMetricsSaver] | None,
) -> fdl.Config[trainer.RolloutTrainer]:
  """A trainer's config, as far as the launcher reads it."""
  return fdl.Config(
      trainer.RolloutTrainer,
      online_metrics_saver=fdl.Config(
          tracking.WandbMetricsSaver, json_metrics_saver=json_metrics_saver
      ),
  )


class RunTrainingTest(absltest.TestCase):

  def test_refuses_a_source_its_record_does_not_rebuild_unless_allowed(self):
    problem = 'this repository has uncommitted changes'
    self.enter_context(
        mock.patch.object(provenance, 'source_states', return_value={})
    )
    self.enter_context(
        mock.patch.object(provenance, 'source_problems', return_value=[problem])
    )
    training = self.enter_context(
        mock.patch.object(rollout_training, 'run_training')
    )
    start_run = self.enter_context(mock.patch.object(tracking, 'start_run'))
    arguments = dict(entity='entity', project='project', name='run')
    with self.assertRaisesRegex(RuntimeError, problem):
      launch.run_training(
          _config(None), RUN, allow_unreproducible=False, **arguments
      )
    training.assert_not_called()
    launch.run_training(
        _config(None), RUN, allow_unreproducible=True, **arguments
    )
    training.assert_called_once()
    self.assertEqual(start_run.call_args.kwargs['source_problems'], [problem])


class JsonMetricsDirectoryTest(absltest.TestCase):

  def test_writes_unplaced_json_metrics_in_the_run_directory(self):
    unplaced = _config(fdl.Config(trainer.JsonMetricsSaver, metrics_dir=''))
    placed = launch.with_json_metrics_directory(unplaced, RUN)
    self.assertEqual(
        placed.online_metrics_saver.json_metrics_saver.metrics_dir,
        f'{RUN}/metrics',
    )
    # a copy, the config given left as it was
    self.assertEqual(
        unplaced.online_metrics_saver.json_metrics_saver.metrics_dir, ''
    )
    elsewhere = _config(
        fdl.Config(trainer.JsonMetricsSaver, metrics_dir='/metrics')
    )
    self.assertEqual(
        launch.with_json_metrics_directory(elsewhere, RUN), elsewhere
    )
    self.assertEqual(
        launch.with_json_metrics_directory(_config(None), RUN), _config(None)
    )


class DefaultWandbNameTest(absltest.TestCase):

  def test_is_the_run_directorys_last_part(self):
    self.assertEqual(launch.default_wandb_name('gs://bucket/a/run/'), 'run')


if __name__ == '__main__':
  absltest.main()
