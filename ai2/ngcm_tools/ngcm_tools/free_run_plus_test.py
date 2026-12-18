"""Free runs of a neuralgcm.plus training checkpoint (`free_run.PlusCheckpointRunner`)."""

import dataclasses
import os
import tempfile

from absl.testing import absltest
import coordax as cx
import jax
import jax.numpy as jnp
from neuralgcm.plus import train
from neuralgcm.plus import train_test
import numpy as np
import pandas as pd
from terrax.core import coordinates
from terrax.training import data_loading
import yaml

from ngcm_tools import free_run
from ngcm_tools.scoring import plus_forecasts

_HOUR = np.timedelta64(1, 'h')


def _train_run(root: str) -> str:
  """Trains a tiny plus run in `root`, as `TrainConfig.run` would, and returns its checkpoints directory."""
  with open(train_test._write_config(root)) as f:  # pylint: disable=protected-access
    config = yaml.safe_load(f)
  config |= {
      'evals': [],
      'wandb': None,
      'experiment_dir': os.path.join(root, 'run'),
  }
  train_config = train.TrainConfig.from_dict(config)
  os.makedirs(train_config.experiment_dir)
  with open(
      os.path.join(train_config.experiment_dir, plus_forecasts.CONFIG_FILE),
      'w',
  ) as f:
    yaml.safe_dump(dataclasses.asdict(train_config), f, sort_keys=False)
  train_config.build().run()
  return os.path.join(train_config.experiment_dir, 'checkpoints')


class _Stopped(Exception):
  pass


class _StopAfter(free_run.FreeRunner):
  """`runner`, raising instead of running a chunk after its first `chunks`, as a preempted job stops."""

  def __init__(self, runner: free_run.FreeRunner, chunks: int):
    self._runner = runner
    self._chunks_left = chunks

  @property
  def names(self) -> tuple[str, ...]:
    return self._runner.names

  def initialize(self, start, seed):
    return self._runner.initialize(start, seed)

  def advance(self, state, chunk_start, steps):
    if not self._chunks_left:
      raise _Stopped()
    self._chunks_left -= 1
    return self._runner.advance(state, chunk_start, steps)


class PlusCheckpointRunnerTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    directory = tempfile.TemporaryDirectory()
    cls.addClassCleanup(directory.cleanup)
    checkpoints = _train_run(directory.name)
    step = max(int(name) for name in os.listdir(checkpoints))
    config = plus_forecasts.run_config(checkpoints)
    cls.model = plus_forecasts.model_from_plus_checkpoint(
        checkpoints, step, config
    )
    cls.datasets = config.data.open()
    pressure = cls.datasets['era5:pressure']
    cls.queries = {
        'era5:pressure': {
            'temperature': train._coordinate(pressure, 'temperature')  # pylint: disable=protected-access
        }
    }
    cls.start = pd.Timestamp(pressure.time.values[0])
    cls.t850 = int(np.flatnonzero(np.isclose(pressure.pressure.values, 850))[0])

  def _runner(self) -> free_run.PlusCheckpointRunner:
    return free_run.PlusCheckpointRunner(
        self.model,
        self.datasets,
        queries=self.queries,
        names=('t850',),
        interval=_HOUR,
    )

  def _stepped_t850(self, seed: int, outputs: int) -> list[np.ndarray]:
    """T850 after each of `outputs` model steps, from `model.initial_state` and `model.step` called directly."""
    loader = plus_forecasts.data_loader(self.datasets)
    timedelta = coordinates.TimeDelta(_HOUR * np.arange(outputs + 1))
    specs = train.rollout_specs(
        timedelta,
        self.model.inputs_spec,
        self.model.forcings_spec,
        {},
        self.datasets,
    )
    end = self.start + pd.Timedelta(_HOUR * outputs)
    ((inputs, forcings),) = list(
        loader.build_eval_inputs(
            *specs,
            dataset_time_slice=(str(self.start), str(end)),
            batch_size_per_device=None,
            time_sample_offset=_HOUR,
            batch_count=1,
        )
    )
    state = self.model.initial_state(
        data_loading.sel_init_fields(inputs),
        forcings,
        cx.field(jax.random.key(seed)),
    )
    maps = []
    for _ in range(outputs):
      state = self.model.step(state, forcings)
      temperature = self.model.observe(state, self.queries, forcings)[
          'era5:pressure'
      ]['temperature']
      maps.append(
          np.asarray(
              temperature.order_as('pressure', 'longitude', 'latitude').data[
                  self.t850
              ]
          )
      )
    return maps

  def test_chunks_carry_the_state_as_stepping_the_model_does(self):
    runner = self._runner()
    state = runner.initialize(self.start, seed=3)
    maps, finite = [], []
    for chunk_start in (self.start, self.start + pd.Timedelta(_HOUR)):
      state, chunk = runner.advance(state, chunk_start, 1)
      maps.extend(chunk.maps['t850'])
      finite.extend(chunk.finite)
    self.assertEqual(finite, [True, True])
    expected = self._stepped_t850(seed=3, outputs=2)
    self.assertLen(maps, len(expected))
    for actual, wanted in zip(maps, expected, strict=True):
      self.assertEqual(actual.shape, wanted.shape)
      np.testing.assert_allclose(actual, wanted, rtol=1e-4, atol=1e-3)

  def test_a_stopped_run_carries_on_from_its_saved_state(self):
    pressure = self.datasets['era5:pressure']
    latitudes = pressure.latitude.values

    def diagnostics():
      return free_run.Diagnostics(
          pressure.longitude.values, latitudes, ('t850',)
      )

    with tempfile.TemporaryDirectory() as directory:
      checkpoints = free_run.SeedCheckpoints(directory, {'test': 1})
      with self.assertRaises(_Stopped):
        free_run.run_seed(
            _StopAfter(self._runner(), chunks=1),
            self.start,
            3,
            2,
            1,
            diagnostics(),
            checkpoints=checkpoints,
        )
      resumed = diagnostics()
      outcome = free_run.run_seed(
          self._runner(), self.start, 3, 2, 1, resumed, checkpoints=checkpoints
      )
    self.assertIsNone(outcome.first_non_finite_hour)
    # the same compiled chunks from the same state give the same outputs
    whole = diagnostics()
    free_run.run_seed(self._runner(), self.start, 3, 2, 1, whole)
    np.testing.assert_array_equal(
        resumed.series().t850.values, whole.series().t850.values
    )

  def test_an_output_is_not_finite_if_a_field_observed_is_not(self):
    runner = self._runner()
    state = runner.initialize(self.start, seed=0)

    def poison(x):
      if jnp.issubdtype(x.dtype, jnp.floating):
        return x * jnp.nan
      return x

    state = jax.tree.map(poison, state)
    _, chunk = runner.advance(state, self.start, 1)
    self.assertEqual(list(chunk.finite), [False])

  def test_refuses_an_interval_the_model_step_does_not_divide(self):
    with self.assertRaisesRegex(ValueError, 'does not divide'):
      free_run.PlusCheckpointRunner(
          self.model,
          self.datasets,
          queries=self.queries,
          names=('t850',),
          interval=self.model.timestep * 3 // 2,
      )


if __name__ == '__main__':
  absltest.main()
