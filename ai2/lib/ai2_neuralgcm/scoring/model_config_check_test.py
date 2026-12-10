"""The check of a fallback model config against the training run's record of its model on wandb."""

from collections.abc import Callable
import copy
import dataclasses
import re
from typing import Any
from unittest import mock

from absl.testing import absltest
import fiddle as fdl
from ai2_neuralgcm.scoring import model_config_check
from ai2_neuralgcm.scoring import scoring_testing as testing
from terrax.core import parallelism
from terrax.toy_model_examples import lorenz96_configurations

ENTITY = 'ai2cm'
PROJECT = 'ngcm-era5'
RUN_ID = 'c5c82440bfbaef48'


@dataclasses.dataclass
class _SpmdMesh:
  """A device mesh's config, as the trainer sets one on the model for its accelerators."""

  x_shards: int
  y_shards: int


def _ticks(values):
  return values


@dataclasses.dataclass
class _Rescale:
  """A transform whose default is a function."""

  scale: float
  get_ticks: Callable[[Any], Any] = _ticks


def _model_config(dt: float = 0.05) -> fdl.Config:
  """A small terrax model's config, as terrax saves it beside a checkpoint: its mesh has no devices."""
  config = lorenz96_configurations.learned_model.as_buildable(
      k_size=12, hidden_size=8
  )
  config.dt = dt
  config.transform.mesh = fdl.Config(parallelism.Mesh)
  return config


def _trained(model_config: fdl.Config) -> fdl.Config:
  """`model_config` as a trainer held it: its mesh set to the trainer's devices."""
  trained = copy.deepcopy(model_config)
  trained.transform.mesh.spmd_mesh = fdl.Config(
      _SpmdMesh, x_shards=2, y_shards=4
  )
  return trained


def _check(
    trainer_fiddle_config: str | None,
    run_id: str | None = RUN_ID,
    allow_mismatch: bool = False,
) -> str:
  """`FallbackCheck` of `_model_config()` against a run that saved `trainer_fiddle_config` on wandb."""
  api = testing.wandb_api(trainer_fiddle_config or '')
  with mock.patch.object(model_config_check.wandb, 'Api', api):
    outcome = model_config_check.FallbackCheck(
        ENTITY, PROJECT, run_id, allow_mismatch
    )(_model_config())
  if run_id:
    api.return_value.run.assert_called_once_with(f'{ENTITY}/{PROJECT}/{run_id}')
  return outcome


class FallbackCheckTest(absltest.TestCase):

  def test_passes_the_trained_model_whatever_devices_it_trained_on(self):
    record = testing.trainer_fiddle_config(_trained(_model_config()))
    self.assertIn('spmd_mesh.x_shards', record)
    self.assertEqual(_check(record), model_config_check.MATCHED)

  def test_refuses_a_model_that_differs_in_a_setting_without_parameters(self):
    record = testing.trainer_fiddle_config(_trained(_model_config(dt=0.1)))
    with self.assertRaises(
        model_config_check.ModelConfigMismatchError
    ) as raised:
      _check(record)
    message = str(raised.exception)
    for expected in (
        RUN_ID,
        'model.dt',
        '0.1',
        '0.05',
        '--allow-model-config-mismatch',
    ):
      self.assertIn(expected, message)

  def test_records_an_allowed_mismatch(self):
    record = testing.trainer_fiddle_config(_trained(_model_config(dt=0.1)))
    with self.assertLogs(level='WARNING') as logs:
      outcome = _check(record, allow_mismatch=True)
    self.assertEqual(outcome, model_config_check.MISMATCH_OVERRIDDEN)
    self.assertIn('model.dt', '\n'.join(logs.output))

  def test_ignores_the_addresses_of_functions_in_defaults(self):
    # a default that is a function prints with its address, which differs between processes
    model_config = _model_config()
    model_config.transform.out_transform = fdl.Config(_Rescale, scale=2.0)
    printed = testing.trainer_fiddle_config(_trained(model_config))
    in_training = re.sub(r'at 0x[0-9a-f]+', 'at 0x7fd6d84f94e0', printed)
    self.assertNotEqual(in_training, printed)
    trained = model_config_check.trained_model_config(in_training)
    self.assertEqual(
        model_config_check.differences(
            trained, model_config_check.printed_model_config(model_config)
        ),
        [],
    )

  def test_refuses_a_run_it_cannot_check_unless_allowed(self):
    for run_id, record, reason in (
        (None, testing.trainer_fiddle_config(_model_config()), 'wandb_run_id'),
        (RUN_ID, 'experiment_dir: str = "gs://bucket/run"', 'model.'),
    ):
      with self.subTest(reason=reason):
        with self.assertRaisesRegex(
            model_config_check.TrainingRecordUnavailableError, reason
        ):
          _check(record, run_id=run_id)
        with self.assertLogs(level='WARNING'):
          self.assertEqual(
              _check(record, run_id=run_id, allow_mismatch=True),
              model_config_check.UNCHECKED_OVERRIDDEN,
          )

  def test_refuses_when_wandb_cannot_give_the_record(self):
    unreachable = mock.Mock(
        side_effect=ConnectionError('api.forge.coreweave.com unreachable')
    )
    check = model_config_check.FallbackCheck(ENTITY, PROJECT, RUN_ID)
    with mock.patch.object(model_config_check.wandb, 'Api', unreachable):
      with self.assertRaisesRegex(
          model_config_check.TrainingRecordUnavailableError, 'unreachable'
      ):
        check(_model_config())

  def test_refuses_without_a_project_to_find_the_run_in(self):
    check = model_config_check.FallbackCheck(ENTITY, None, RUN_ID)
    with self.assertRaisesRegex(
        model_config_check.TrainingRecordUnavailableError, 'WANDB_PROJECT'
    ):
      check(_model_config())


if __name__ == '__main__':
  absltest.main()
