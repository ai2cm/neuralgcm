"""Free runs of a neuralgcm.plus training checkpoint (`free_run.PlusCheckpointRunner`)."""

import dataclasses
import os
import tempfile

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import partial_init_test
from neuralgcm.plus import train
from neuralgcm.plus import train_test
from neuralgcm.plus import training_test_utils
import numpy as np
import pandas as pd
from terrax.core import coordinates
from terrax.training import data_loading
import xarray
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


# the ACE2-ERA5 fluxes of the ERA5 fluxes `era5`, positive downward, written out by hand from their definitions
def _expected_ace(era5: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  return {
      'DSWRFsfc': era5['surface_solar_radiation_downwards'],
      'DLWRFsfc': era5['surface_thermal_radiation_downwards'],
      'USWRFsfc': (
          era5['surface_solar_radiation_downwards']
          - era5['surface_net_solar_radiation']
      ),
      'ULWRFsfc': (
          era5['surface_thermal_radiation_downwards']
          - era5['surface_net_thermal_radiation']
      ),
      'USWRFtoa': (
          era5['toa_incident_solar_radiation'] - era5['top_net_solar_radiation']
      ),
      'ULWRFtoa': -era5['top_net_thermal_radiation'],
      'LHTFLsfc': -era5['surface_latent_heat_flux'],
      'SHTFLsfc': -era5['surface_sensible_heat_flux'],
  }


class PlusCheckpointRunnerFluxesTest(absltest.TestCase):
  """A plus model with a flux operator, its other parameters and statistics copied from a model without one, as the
  frozen-core flux fine-tune warm starts (`neuralgcm.plus.partial_init`)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # pylint: disable=protected-access
    cls.source = partial_init_test._build(partial_init_test._tiny_config())
    demo_test_utils.randomize_statistics(cls.source)
    cls.model = partial_init_test._build(
        partial_init_test._tiny_with_fluxes(), seed=1
    )
    partial_init_test._copy(cls.source, cls.model)
    # pylint: enable=protected-access
    new_statistics = nnx.state(
        cls.model,
        nnx.All(
            nnx.Any(*nnx_adapter.NORMALIZATION_STATISTICS),
            nnx.filterlib.PathContains(free_run.FLUX_DATA_KEY),
        ),
    )
    demo_test_utils.randomize_statistics(new_statistics, seed=1)
    nnx.update(cls.model, new_statistics)
    cls.datasets = training_test_utils.training_data()
    pressure = cls.datasets['era5:pressure']
    cls.queries = {
        'era5:pressure': {
            'temperature': train._coordinate(pressure, 'temperature')  # pylint: disable=protected-access
        }
    }
    cls.start = pd.Timestamp(pressure.time.values[0])
    # the TOA incident solar radiation, different at every time and place
    times = pressure.time.values
    shape = (len(times), pressure.longitude.size, pressure.latitude.size)
    cls.toa_incident = 300.0 + np.arange(np.prod(shape)).reshape(shape) % 97
    cls.flux_store = xarray.Dataset(
        {
            free_run.TOA_INCIDENT_SOLAR: (
                ('time', 'longitude', 'latitude'),
                cls.toa_incident.astype(np.float32),
            )
        },
        coords={
            'time': times,
            'longitude': pressure.longitude.values,
            'latitude': pressure.latitude.values,
        },
    )

  def _runner(self, model, flux_store=None) -> free_run.PlusCheckpointRunner:
    return free_run.PlusCheckpointRunner(
        model,
        self.datasets,
        queries=self.queries,
        names=('t850',),
        interval=_HOUR,
        flux_store=flux_store,
    )

  def _run(self, runner, seed: int, outputs: int) -> list[free_run.Chunk]:
    state = runner.initialize(self.start, seed)
    chunks = []
    for index in range(outputs):
      state, chunk = runner.advance(
          state, self.start + pd.Timedelta(_HOUR * index), 1
      )
      chunks.append(chunk)
    return chunks

  def test_holds_the_operators_fluxes_in_ace_names_and_signs(self):
    runner = self._runner(self.model, self.flux_store)
    self.assertEqual(runner.names, ('t850',) + free_run.FLUX_FIELDS)
    # the forcings over the run, for observing its states directly
    loader = plus_forecasts.data_loader(self.datasets)
    specs = train.rollout_specs(
        coordinates.TimeDelta(_HOUR * np.arange(3)),
        self.model.inputs_spec,
        self.model.forcings_spec,
        {},
        self.datasets,
    )
    ((_, forcings),) = list(
        loader.build_eval_inputs(
            *specs,
            dataset_time_slice=(
                str(self.start),
                str(self.start + pd.Timedelta(_HOUR * 2)),
            ),
            batch_size_per_device=None,
            time_sample_offset=_HOUR,
            batch_count=1,
        )
    )
    grid = cx.coords.extract(
        self.queries['era5:pressure']['temperature'], coordinates.LonLatGrid
    )
    flux_query = {
        free_run.FLUX_DATA_KEY: {
            variable: grid for variable in free_run.ERA5_FLUX_VARIABLES
        }
    }
    state = runner.initialize(self.start, seed=2)
    for index in range(2):
      state, chunk = runner.advance(
          state, self.start + pd.Timedelta(_HOUR * index), 1
      )
      # the state each output is of, observed by the flux operator directly
      observed = self.model.observe(state, flux_query, forcings)[
          free_run.FLUX_DATA_KEY
      ]
      era5 = {
          variable: np.asarray(
              observed[variable].order_as('longitude', 'latitude').data
          )
          for variable in free_run.ERA5_FLUX_VARIABLES
      }
      # the output `index + 1` hours from the start
      era5[free_run.TOA_INCIDENT_SOLAR] = self.toa_incident[index + 1]
      # Jitted and eager float32 evaluations of the same network differ by rounding, here up to about 1e-4 of its
      # outputs (the untrained network's are large); a difference of two outputs carries that error in absolute terms.
      atol = 1e-4 * max(np.abs(values).max() for values in era5.values())
      for name, expected in _expected_ace(era5).items():
        self.assertEqual(chunk.maps[name].shape, (1,) + expected.shape)
        np.testing.assert_allclose(
            chunk.maps[name][0], expected, rtol=0, atol=atol, err_msg=name
        )

  def test_observing_the_fluxes_leaves_the_run_bitwise_unchanged(self):
    without = self._run(self._runner(self.source), seed=5, outputs=3)
    with_fluxes = self._run(
        self._runner(self.model, self.flux_store), seed=5, outputs=3
    )
    for chunk, flux_chunk in zip(without, with_fluxes, strict=True):
      self.assertEqual(list(flux_chunk.finite), list(chunk.finite))
      self.assertEqual(
          flux_chunk.maps['t850'].tobytes(), chunk.maps['t850'].tobytes()
      )

  def test_fluxes_do_not_count_towards_finite(self):
    model = nnx.clone(self.model)
    flux_parameters = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.filterlib.PathContains(free_run.FLUX_DATA_KEY)),
    )
    nnx.update(model, jax.tree.map(lambda x: x * jnp.nan, flux_parameters))
    (chunk,) = self._run(self._runner(model, self.flux_store), 0, 1)
    self.assertEqual(list(chunk.finite), [True])
    self.assertTrue(np.isnan(chunk.maps['DSWRFsfc']).all())
    self.assertTrue(np.isfinite(chunk.maps['t850']).all())

  def test_needs_a_model_with_the_flux_operator(self):
    with self.assertRaisesRegex(ValueError, 'surface_and_toa_fluxes'):
      self._runner(self.source, self.flux_store)


if __name__ == '__main__':
  absltest.main()
