"""Tests of training a model from a YAML configuration."""

import dataclasses
import os
import shutil
from typing import TypeVar
from unittest import mock

from absl.testing import absltest
import coordax as cx
import dacite
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from neuralgcm.plus import train
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
from terrax.core import coordinates
from terrax.core import normalizations
from terrax.core import parallelism
from terrax.core import xarray_utils
from terrax.training import data_loading
from terrax.training import model_calibrators
from terrax.training import trainer
import xarray
import yaml

# The training of the demo configuration, as `TrainConfig` entries.
DEMO_TRAINING = yaml.safe_load("""
data:
  datasets:
    era5:pressure: pressure.zarr
    era5:surface: surface.zarr
    era5:precip: precip.zarr
    era5:ocean_surface: surface.zarr
  time_slice: {start: '1979', end: '2023'}
  time_sample_offset: 6h
  batch_size: 1
  shuffle_buffer_size: 21474836480
loss:
  targets:
    era5:pressure:
      variables:
        geopotential: 0.85
        temperature: 1.0
        u_component_of_wind: 1.0
        v_component_of_wind: 1.0
        specific_humidity: 0.4
      scales: pressure_loss
      min_level: 10.0
    era5:surface:
      variables:
        2m_temperature: 1.0
        2m_dewpoint_temperature: 0.3
        10m_u_component_of_wind: 0.35
        10m_v_component_of_wind: 0.35
        mean_evaporation_rate: 0.5
        mean_sea_level_pressure: 1.0
        top_net_thermal_radiation: 0.25
      scales: surface_loss
    era5:precip:
      variables:
        total_precipitation_6hr: 1.0
      weight: 2.0
      scales: precip_loss
      skip_nan: true
  spectral: true
  wavenumber_weighting:
    cutoff_wavenumber: 50.0
    inflection_factor: 0.7
    width_factor: 0.1
  wavenumber_scaling_power: 0.5
  lead_time_scaling:
    base_squared_error_in_hours: 18.0
    asymptotic_squared_error_in_hours: 240.0
    asymptotic_norm: 0.04
    norm_transition_timescale_in_hours: 36.0
    norm_transition_power: 1.0
optimizer:
  learning_rate: 5.0e-4
  b1: 0.9
  b2: 0.95
  eps: 1.0e-6
  decay:
    transition_begin: 15000
    transition_steps: 10000
    decay_rate: 0.5
stages:
  - {steps: 2500, rollout: 6h, target_interval: 6h}
  - {steps: 5000, rollout: 24h, target_interval: 6h}
  - {steps: 7500, rollout: 48h, target_interval: 6h}
  - {steps: 10000, rollout: 72h, target_interval: 6h}
calibration:
  time_slice: {start: '2005-01-01', end: '2005-01-30'}
  batch_count: 10
ensemble_size: 2
ema_num_steps: 100
""")

# Loss scale tables holding the demo's loss scales.
DEMO_LOSS_SCALES = {
    'pressure_loss': model_data_lib.scale_table(
        {}, demo._PRESSURE_LOSS_NORM_PROFILES, 'pressure'
    ),
    'surface_loss': model_data_lib.scale_table(
        demo._SURFACE_LOSS_NORM_SCALES, {}, 'pressure'
    ),
    'precip_loss': model_data_lib.scale_table(
        demo._PRECIP_LOSS_NORM_SCALES, {}, 'pressure'
    ),
}
_GRID = coordinates.LonLatGrid.TL63()
_DEMO_COORDS = {
    'era5:pressure': cx.coords.compose(
        coordinates.PressureLevels.with_era5_levels(), _GRID
    ),
    'era5:surface': _GRID,
    'era5:precip': _GRID,
}
_DEMO_TARGETS = {
    'era5:pressure': demo.CORE_PRESSURE_VARS,
    'era5:surface': demo.CORE_SURFACE_VARS,
    'era5:precip': demo.PRECIP_VARS,
}


def _demo_trainer_kwargs() -> dict:
  """Returns the arguments the demo configuration builds its trainer with."""
  kwargs = {}

  def capture(**k):
    kwargs.update(k)

  with (
      mock.patch.object(trainer, 'RolloutTrainer', capture),
      mock.patch.object(demo, 'construct_model', lambda **k: None),
      mock.patch.object(xarray, 'open_zarr', lambda *a, **k: xarray.Dataset()),
  ):
    demo.get_config(
        pressure_era5_path='',
        surface_era5_path='',
        precip_era5_path='',
        ensemble_shards=1,
    )
  return kwargs


def _dataset(names, coord) -> xarray.Dataset:
  """A dataset of zeros on `coord` at two times."""
  timedelta = coordinates.TimeDelta(np.arange(2) * np.timedelta64(6, 'h'))
  # coordax fields hold jax_datetime values, but its signature omits them.
  start = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
  fields = {
      v: cx.field(
          np.zeros(cx.coords.compose(timedelta, coord).shape, np.float32),
          timedelta,
          coord,
      )
      for v in names
  }
  fields['time'] = start + timedelta.fields['timedelta']
  data = xarray_utils.ensure_time_axis(xarray_utils.to_xarray({'': fields}))
  return data['']


def _canonical(spec):
  """`spec` with each coordinate composed of its parts, dropping scalars."""
  return jax.tree.map(
      lambda c: cx.coords.compose(*c.coordinates),
      spec,
      is_leaf=lambda x: isinstance(x, cx.CartesianProduct),
  )


T = TypeVar('T')


def _parse(cls: type[T], key: str) -> T:
  return dacite.from_dict(
      cls, DEMO_TRAINING[key], config=dacite.Config(strict=True)
  )


def _parse_list(cls: type[T], key: str) -> list[T]:
  config = dacite.Config(strict=True)
  return [dacite.from_dict(cls, v, config=config) for v in DEMO_TRAINING[key]]


def _calibration_datasets(stage: trainer.TrainStage, days: int) -> dict:
  """Datasets of the variables of `stage`, every 6 hours from 2005-01-01.

  Pressure-level variables and ocean forcings have physical values, which the
  model is stepped from; other variables are zeros.
  """
  count = days * 4
  interval = np.timedelta64(6, 'h')
  timedelta = coordinates.TimeDelta(np.arange(count) * interval)
  # coordax fields hold jax_datetime values, but its signature omits them.
  start = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
  grid = demo_test_utils.grids().model.lon_lat_grid
  levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
  values = {
      'era5:pressure': test_utils.pressure_level_dataset(
          grid, levels, start, timedelta
      )
  }
  hourly = demo_test_utils.forcings(count * 6)['era5:ocean_surface']
  values['era5:ocean_surface'] = {
      k: f.isel(timedelta=slice(None, None, 6)) for k, f in hourly.items()
  }
  fields = {}
  for key, spec in (stage.inputs_spec | stage.dynamic_inputs_spec).items():
    fields[key] = {'time': start + timedelta.fields['timedelta']}
    for name, coord in spec.items():
      if name == 'time':
        continue
      spatial = [
          c
          for c in cx.coords.canonicalize(coord)
          if not isinstance(c, coordinates.TimeDelta)
      ]
      zeros = np.zeros(cx.coords.compose(timedelta, *spatial).shape)
      default = cx.field(zeros.astype(np.float32), timedelta, *spatial)
      fields[key][name] = values.get(key, {}).get(name, default)
  datasets = xarray_utils.ensure_time_axis(xarray_utils.to_xarray(fields))
  # Shift from the start of the test's data to the demo's calibration period.
  shift = np.datetime64(demo_test_utils.START) - np.datetime64('2005-01-01')
  return {
      key: dataset.assign_coords(time=dataset.time.values - shift)
      for key, dataset in datasets.items()
  }


def _write_config(root: str) -> str:
  """Writes data, model data and a training config to `root`."""
  datasets = {}
  for key, dataset in training_test_utils.training_data().items():
    path = os.path.join(root, f'{key.replace(":", "_")}.nc')
    dataset.to_netcdf(path)
    datasets[key] = path
  model_data = demo_test_utils.model_data()
  surface_path = os.path.join(root, 'surface.nc')
  model_data.surface.to_netcdf(surface_path)
  scales = {}
  for name, table in model_data.scales.items():
    scales[name] = os.path.join(root, f'scale_{name}.nc')
    table.to_netcdf(scales[name])
  config = {
      'experiment_dir': os.path.join(root, 'experiment'),
      'model': training_test_utils.tiny_model_config(),
      'model_data': {'surface_path': surface_path, 'scales': scales},
      'data': {'datasets': datasets, 'time_sample_offset': '1h'},
      'loss': {
          'targets': {
              'era5:pressure': {
                  'variables': {v: 1.0 for v in demo.CORE_PRESSURE_VARS},
                  'scales': 'pressure_correction',
              },
          },
          'spectral': True,
          'wavenumber_weighting': {'cutoff_wavenumber': 20.0},
          'wavenumber_scaling_power': 0.5,
          'lead_time_scaling': {'base_squared_error_in_hours': 18.0},
      },
      # Two stages, so that a run can resume between them.
      'stages': [{'steps': 1, 'rollout': '2h'}, {'steps': 1, 'rollout': '2h'}],
      'calibration': {
          'time_slice': {'start': '2020-01-01T00', 'end': '2020-01-01T11'},
          'batch_count': 2,
      },
      'log_every': 1,
      'checkpoint_every': 1,
  }
  path = os.path.join(root, 'config.yaml')
  with open(path, 'w') as f:
    yaml.safe_dump(config, f)
  return path


class TrainTest(absltest.TestCase):

  def test_trains_and_resumes(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    run = config.build()
    trained = run.run()
    params = jax.tree.leaves(trained.params)
    self.assertTrue(all(np.isfinite(x).all() for x in params))
    # The moving average starts at the initial parameters and lags them, so
    # it differs from the parameters only if training changed them.
    ema = jax.tree.leaves(trained.ema_params)
    self.assertTrue(any((x != y).any() for x, y in zip(params, ema)))
    counters = nnx.state(run.model, normalizations.StreamingCounter)
    self.assertNotEmpty(jax.tree.leaves(counters))
    self.assertTrue(all((c > 0).all() for c in jax.tree.leaves(counters)))
    checkpoints = os.path.join(config.experiment_dir, 'checkpoints')
    self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])

    def resume():
      # A resumed run restores the statistics rather than collecting them.
      resumed_run = config.build()
      with mock.patch.object(
          train.CalibrationConfig, 'calibrate', side_effect=AssertionError
      ):
        resumed = resumed_run.run()
      jax.tree.map(np.testing.assert_array_equal, resumed, trained)
      jax.tree.map(
          np.testing.assert_array_equal,
          resumed_run.statistics(),
          run.statistics(),
      )

    with self.subTest('resumes_without_training'):
      resume()
    with self.subTest('resumes_at_a_stage'):
      # A run stopped after the first stage continues to the same state.
      shutil.rmtree(os.path.join(checkpoints, '2'))
      resume()
      self.assertCountEqual(os.listdir(checkpoints), ['1', '2'])

  def test_model_with_normalization_needs_calibration(self):
    path = _write_config(self.create_tempdir().full_path)
    with open(path) as f:
      config = train.TrainConfig.from_dict(yaml.safe_load(f))
    config = dataclasses.replace(config, calibration=None)
    with self.assertRaisesRegex(ValueError, 'calibration'):
      config.run()


class ConfigTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    with open(_write_config(self.create_tempdir().full_path)) as f:
      self.config = yaml.safe_load(f)

  def _assert_raises(self, regex, **changes):
    config = self.config | changes
    with self.assertRaisesRegex(ValueError, regex):
      train.TrainConfig.from_dict(config)

  def test_valid_config(self):
    train.TrainConfig.from_dict(self.config)

  def test_invalid_training_raises(self):
    self._assert_raises('at least one stage', stages=[])
    self._assert_raises('ensemble_size', ensemble_size=1)
    self._assert_raises('log_every', log_every=0)
    self._assert_raises('checkpoint_every', checkpoint_every=0)
    calibration = dict(self.config['calibration'], batch_count=0)
    self._assert_raises('batch_count', calibration=calibration)

  def test_invalid_time_slice_raises(self):
    for name in ('start', 'end'):
      with self.subTest(name=name):
        time_slice = {'start': '2020', 'end': '2021'} | {name: 'soon'}
        data = dict(self.config['data'], time_slice=time_slice)
        self._assert_raises(f'{name} must be a time', data=data)

  def test_targets_without_dataset_raise(self):
    data = dict(self.config['data'], datasets={})
    self._assert_raises('no dataset', data=data)

  def test_invalid_stages_raise(self):
    for stage, regex in [
        ({'steps': 0, 'rollout': '2h'}, 'at least one step'),
        ({'steps': 1, 'rollout': '3h', 'target_interval': '2h'}, 'multiple'),
        ({'steps': 1, 'rollout': '2h', 'target_interval': '0h'}, 'positive'),
    ]:
      with self.subTest(stage=stage):
        self._assert_raises(regex, stages=[stage])

  def test_min_level_without_levels_raises(self):
    model_data = demo_test_utils.model_data()
    targets = train.TargetsConfig(
        variables={'temperature': 1.0},
        scales='pressure_correction',
        min_level=10.0,
    )
    with self.assertRaisesRegex(ValueError, 'no vertical levels'):
      targets.build({'temperature': _GRID}, model_data, [], [])


class DemoParityTest(absltest.TestCase):
  """`DEMO_TRAINING` builds the training of the demo configuration."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.demo = _demo_trainer_kwargs()

  def test_loss(self):
    loss_config = _parse(train.LossConfig, 'loss')
    coords = {
        key: {v: _DEMO_COORDS[key] for v in names}
        for key, names in _DEMO_TARGETS.items()
    }
    model_data = dataclasses.replace(
        demo_test_utils.model_data(), scales=DEMO_LOSS_SCALES
    )
    loss = loss_config.build(coords, model_data)
    process = loss_config.process_observations()
    demo_loss = self.demo['train_schedule'].stages[0].loss
    demo_process = self.demo['process_observations']

    rng = np.random.default_rng(0)
    # The demo's processing shards batches over devices.
    batch = cx.SizedAxis('batch', jax.device_count())
    ensemble = cx.SizedAxis('ensemble', 2)

    # Values of about the inverse of their loss scale, so that every
    # variable contributes to the loss.
    magnitudes = {
        v: 1 / np.mean(scales[1]) if isinstance(scales, tuple) else 1 / scales
        for v, scales in (
            demo._PRESSURE_LOSS_NORM_PROFILES
            | demo._SURFACE_LOSS_NORM_SCALES
            | demo._PRECIP_LOSS_NORM_SCALES
        ).items()
    }

    def sample(*axes):
      return {
          key: {
              v: cx.field(
                  magnitudes[v]
                  * rng.normal(size=cx.coords.compose(*axes, c).shape),
                  *axes,
                  c,
              )
              for v, c in variables.items()
          }
          for key, variables in coords.items()
      }

    predictions = sample(ensemble, batch)
    targets = sample(batch)
    # Precipitation is missing at some times, which both losses skip.
    precip = np.array(targets['era5:precip']['total_precipitation_6hr'].data)
    precip[:, :5] = np.nan
    targets['era5:precip']['total_precipitation_6hr'] = cx.field(
        precip, batch, _GRID
    )
    times = coordinates.TimeDelta(
        np.arange(1, 5) * np.timedelta64(6, 'h')
    ).fields['timedelta']
    context = {'times': times, 'timedelta': times.isel({'timedelta': 1})}

    def total(loss, process):
      evaluator = loss.with_context(context)
      agg = evaluator.evaluate(process(predictions), process(targets))
      return float(evaluator.evaluate_total({}, {}, agg).data)

    expected = total(demo_loss, demo_process)
    self.assertTrue(np.isfinite(expected))
    # Both compute the same operations in the same order, and their totals
    # were measured to be equal.
    np.testing.assert_allclose(total(loss, process), expected, rtol=1e-6)

  def test_optimizer(self):
    optimizer = _parse(train.OptimizerConfig, 'optimizer').build()
    demo_optimizer = self.demo['optimization_config'].optimizer
    params = {'w': jnp.linspace(-1.0, 1.0, 5)}
    grads = {'w': jnp.linspace(0.5, -2.0, 5)}
    state = optimizer.init(params)
    self.assertEqual(
        jax.tree.structure(state),
        jax.tree.structure(demo_optimizer.init(params)),
    )
    for step in [0, 15_000, 25_000]:
      with self.subTest(step=step):
        at_step = jax.tree.map(
            lambda x, s=step: jnp.full_like(x, s)
            if jnp.issubdtype(x.dtype, jnp.integer)
            else x,
            state,
        )
        updates, _ = optimizer.update(grads, at_step, params)
        expected, _ = demo_optimizer.update(grads, at_step, params)
        np.testing.assert_array_equal(
            jax.tree.leaves(updates), jax.tree.leaves(expected)
        )
    self.assertEqual(
        DEMO_TRAINING['ema_num_steps'],
        self.demo['optimization_config'].ema_num_steps,
    )
    self.assertEqual(
        DEMO_TRAINING['ensemble_size'], self.demo['ensemble_axis'].size
    )

  def test_stages(self):
    data = _parse(train.DataConfig, 'data')
    stages = _parse_list(train.StageConfig, 'stages')
    model = demo_test_utils.model_config().build(
        parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(0)
    )
    variables = {k: list(v) for k, v in _DEMO_TARGETS.items()}
    datasets = {
        key: _dataset(names, _DEMO_COORDS[key])
        for key, names in variables.items()
    }
    datasets['era5:ocean_surface'] = _dataset(
        demo.OCEAN_VARS + demo.ICE_VARS, _GRID
    )
    demo_stages = self.demo['train_schedule'].stages
    self.assertLen(stages, len(demo_stages))
    for i, (stage, demo_stage) in enumerate(zip(stages, demo_stages)):
      with self.subTest(stage=i):
        inputs_spec, forcings_spec = train.rollout_specs(
            stage.build().timedelta,
            model.inputs_spec,
            model.forcings_spec,
            variables,
            datasets,
        )
        self.assertEqual(inputs_spec, _canonical(demo_stage.inputs_spec))
        self.assertEqual(
            forcings_spec, _canonical(demo_stage.dynamic_inputs_spec)
        )
        self.assertEqual(stage.steps, demo_stage.duration)
        self.assertEqual(
            timesteps.parse_timedelta(data.time_sample_offset),
            demo_stage.time_sample_offset,
        )
        self.assertEqual(data.batch_size, demo_stage.batch_size_per_device)
        self.assertEqual(
            data.shuffle_buffer_size, demo_stage.shuffle_buffer_size
        )
        assert data.time_slice is not None
        self.assertEqual(
            data.time_slice.as_tuple(), demo_stage.train_time_slice
        )


class DemoCalibrationTest(absltest.TestCase):
  """`DEMO_TRAINING` collects the statistics the demo configuration does."""

  def test_matches_demo_calibrator(self):
    with demo_test_utils.small_grid_patches():
      kwargs = _demo_trainer_kwargs()
    [demo_calibrator] = [
        c
        for c in kwargs['calibration_modules']
        if isinstance(c, model_calibrators.CollectNormalizationStats)
    ]
    calibration = _parse(train.CalibrationConfig, 'calibration')
    start, end = calibration.time_slice.as_tuple()
    self.assertEqual(
        demo_calibrator,
        model_calibrators.CollectNormalizationStats(
            train_stage_idx=0,
            rng_seed=calibration.seed,
            time_start=start,
            time_end=end,
            batch_count=calibration.batch_count,
        ),
    )
    # One sample tests the collection, while the demo's calibrator, which
    # retraces the model for each sample, takes about 50 s per sample and model.
    demo_calibrator = dataclasses.replace(
        demo_calibrator, time_end='2005-01-02', batch_count=1
    )
    calibration = dataclasses.replace(
        calibration,
        time_slice=train.TimeSlice('2005-01-01', '2005-01-02'),
        batch_count=1,
    )
    schedule = kwargs['train_schedule']
    datasets = _calibration_datasets(schedule.stages[0], days=2)
    loader = data_loading.DataLoader(datasets)

    reference = demo_test_utils.calibrated_reference_model(
        random_statistics=False
    )
    model = demo_test_utils.plus_model(reference)
    # The demo model derives the keys of its random processes from a key
    # differently from `Model.initial_state`.
    with mock.patch.object(
        type(reference),
        'initialize_random_processes',
        demo_test_utils.init_reference_random_processes,
    ):
      demo_calibrator(reference, loader, schedule)

    data = _parse(train.DataConfig, 'data')
    stage = _parse_list(train.StageConfig, 'stages')[0].build()
    calibration.calibrate(
        model,
        loader,
        datasets,
        {k: list(v) for k, v in _DEMO_TARGETS.items()},
        stage.timedelta,
        timesteps.parse_timedelta(data.time_sample_offset),
    )

    expected = dict(
        nnx.to_flat_state(
            nnx.state(
                demo_test_utils.plus_model(reference),
                nnx_adapter.NORMALIZATION_STATISTICS,
            )
        )
    )
    actual = dict(
        nnx.to_flat_state(
            nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)
        )
    )
    self.assertEqual(set(actual), set(expected))
    for path, variable in actual.items():
      for k, field in variable.get_value().items():
        expected_field = expected[path].get_value()[k]
        np.testing.assert_array_equal(
            field.data, expected_field.data, err_msg=f'{path} {k}'
        )
        if isinstance(variable, normalizations.StreamingCounter):
          self.assertTrue((expected_field.data > 0).all(), msg=f'{path} {k}')


if __name__ == '__main__':
  absltest.main()
