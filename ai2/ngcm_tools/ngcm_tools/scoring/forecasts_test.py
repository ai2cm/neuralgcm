"""The eval start dates, the ensembles forecasters are run in, and the restoring of a training checkpoint."""

import json
import pathlib
import pickle
import shutil
import tempfile
from unittest import mock

from absl.testing import absltest
from dinosaur import jax_numpy_utils as dinosaur_jax_numpy_utils
from fiddle.experimental import serialization
from flax import nnx
import jax
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from terrax.core import api
from terrax.core import checkpointing as model_checkpointing
from terrax.toy_model_examples import lorenz96_configurations
from terrax.training import checkpointing
import xarray

from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import scoring_testing as testing


class _SeedForecaster(forecasts.Forecaster):
  """Forecasts its seed everywhere, recording the start dates it was run from."""

  def __init__(self):
    self.starts = []

  @property
  def variables(self) -> tuple[str, ...]:
    return (fields.TEMPERATURE_2M,)

  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    self.starts.append(start)
    return testing.truth(seed=0)[[fields.TEMPERATURE_2M]] * 0 + seed


class EvalStartDatesTest(absltest.TestCase):

  def test_are_64_days_11_days_apart_alternating_00_and_12_utc_within_2024_and_2025(
      self,
  ):
    starts = forecasts.eval_start_dates()
    self.assertLen(starts, 64)
    self.assertEqual(
        starts[:3],
        [
            pd.Timestamp('2024-01-03T00'),
            pd.Timestamp('2024-01-14T12'),
            pd.Timestamp('2024-01-25T00'),
        ],
    )
    self.assertEqual({start.hour for start in starts[::2]}, {0})
    self.assertEqual({start.hour for start in starts[1::2]}, {12})
    self.assertLess(
        starts[-1] + pd.Timedelta(hours=fields.LEAD_HOURS[-1]),
        pd.Timestamp('2026-01-01'),
    )

  def test_refuses_more_than_fit_before_2026(self):
    with self.assertRaisesRegex(ValueError, 'count'):
      forecasts.eval_start_dates(70)


class EnsembleForecastsTest(absltest.TestCase):

  def test_seeds_member_m_of_the_ith_start_date_with_1000_i_plus_m(self):
    forecaster = _SeedForecaster()
    starts = forecasts.eval_start_dates(3)
    ensembles = list(
        forecasts.ensemble_forecasts(forecaster, starts, members=2)
    )
    self.assertEqual([start for start, _ in ensembles], starts)
    seeds = [
        ensemble[fields.TEMPERATURE_2M]
        .isel({fields.LEAD_DIM: 0, 'longitude': 0, 'latitude': 0})
        .values.tolist()
        for _, ensemble in ensembles
    ]
    self.assertEqual(seeds, [[0, 1], [1000, 1001], [2000, 2001]])
    np.testing.assert_array_equal(ensembles[0][1][fields.MEMBER_DIM], [0, 1])


_STEP = 7


def _toy_config(hidden_size: int = 8, dt: float = 0.05):
  """The fiddle config of a small terrax model (Lorenz-96 with a learned update), with parameters."""
  config = lorenz96_configurations.learned_model.as_buildable(
      k_size=12, hidden_size=hidden_size
  )
  config.dt = dt
  return config


def _serialized(config) -> str:
  """`config` serialized as terrax keeps a run's model config."""
  return json.dumps(
      model_checkpointing.without_paths(
          json.loads(serialization.dump_json(config))
      )
  )


def _params(model: api.Model) -> dict:
  return nnx.to_pure_dict(nnx.state(model, nnx.Param))


def _save_training_run(directory: pathlib.Path, config) -> dict:
  """Saves a checkpoint at `_STEP` of `config`'s model as terrax's trainer lays one out, returning its EMA weights.

  The EMA weights are the model's initial parameters plus distinct offsets, so a model built from `config` holds
  them only once they are restored.
  """
  model = api.Model.from_fiddle_config(config)
  params = model_checkpointing.split_model_state_for_saving(model).params
  leaves, treedef = jax.tree.flatten(params)
  ema_params = jax.tree.unflatten(
      treedef, [leaf + index + 1.5 for index, leaf in enumerate(leaves)]
  )
  with checkpointing.training_manager(
      str(directory), ocp.CheckpointManagerOptions(), _serialized(config)
  ) as manager:
    manager.save(
        _STEP,
        args=ocp.args.Composite(
            ema_params=ocp.args.StandardSave(ema_params),
            metadata=ocp.args.JsonSave({'step': _STEP}),
        ),
    )
  return nnx.to_pure_dict(ema_params)


def _lose_model_config(directory: pathlib.Path) -> None:
  """Deletes the run's root metadata, as orbax does when a run resumed on gs:// restarts."""
  shutil.rmtree(directory / 'metadata')


def _assert_trees_equal(
    test: absltest.TestCase, actual: dict, expected: dict
) -> None:
  test.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
  for actual_leaf, expected_leaf in zip(
      jax.tree.leaves(actual), jax.tree.leaves(expected)
  ):
    np.testing.assert_array_equal(actual_leaf, expected_leaf)


class ModelFromTrainingCheckpointTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.directory = pathlib.Path(temporary.name, 'checkpoints')
    self.ema_params = _save_training_run(self.directory, _toy_config())

  def test_restores_the_ema_weights_into_the_runs_own_config(self):
    model = forecasts.model_from_training_checkpoint(str(self.directory), _STEP)
    _assert_trees_equal(self, _params(model), self.ema_params)

  def test_refuses_a_run_that_has_lost_its_config(self):
    _lose_model_config(self.directory)
    with self.assertRaisesRegex(FileNotFoundError, '_ROOT_METADATA'):
      forecasts.model_from_training_checkpoint(str(self.directory), _STEP)


class Float32DotAlgorithmTest(absltest.TestCase):
  """Only Google's released models change dinosaur's float32 matmul algorithm."""

  def setUp(self):
    super().setUp()
    # restored when the test ends, as the forecasters set it for the process
    self.default = dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM
    self.enter_context(
        mock.patch.object(
            dinosaur_jax_numpy_utils, 'FLOAT32_DOT_ALGORITHM', self.default
        )
    )
    self.assertNotEqual(self.default, jax.lax.Precision.HIGHEST)

  def test_the_released_model_is_built_at_the_highest_precision(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    checkpoint = pathlib.Path(temporary.name, 'released.pkl')
    checkpoint.write_bytes(pickle.dumps({'checkpoint': 'released'}))
    algorithms = []

    def from_checkpoint(loaded):
      self.assertEqual(loaded, {'checkpoint': 'released'})
      algorithms.append(dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM)
      return mock.Mock()

    with mock.patch.object(
        forecasts.neuralgcm.PressureLevelModel,
        'from_checkpoint',
        from_checkpoint,
    ):
      forecasts.ReleasedModelForecaster(str(checkpoint), data=mock.Mock())
    self.assertEqual(algorithms, [jax.lax.Precision.HIGHEST])
    self.assertEqual(
        dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM,
        jax.lax.Precision.HIGHEST,
    )

  def test_a_training_checkpoint_keeps_dinosaurs_default(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    directory = pathlib.Path(temporary.name, 'checkpoints')
    _save_training_run(directory, _toy_config())
    with mock.patch.object(forecasts.api.InferenceModel, 'from_model_api'):
      forecasts.TrainingCheckpointForecaster(str(directory), _STEP, mock.Mock())
    self.assertEqual(
        dinosaur_jax_numpy_utils.FLOAT32_DOT_ALGORITHM, self.default
    )


if __name__ == '__main__':
  absltest.main()
