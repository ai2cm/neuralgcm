# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import itertools
import json
import os

from absl.testing import absltest
import coordax as cx
import fiddle as fdl
from fiddle.experimental import serialization
from flax import nnx
import jax
import jax_datetime as jdt
from neuralgcm.training import rollout_training
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config
import numpy as np
import pandas as pd
import pytest
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import parallelism
from terrax.core import pytree_utils
from terrax.core import transforms
from terrax.core import typing
from terrax.core import xarray_utils
from terrax.training import checkpointing
from terrax.training import data_loading
from terrax.training import train_utils
import xarray


_GAS_CONSTANT_DRY_AIR = 287.0  # J / (kg K)


def _tiny_model_kwargs() -> dict[str, object]:
  """`get_config` arguments for a model that runs quickly on CPU.

  The dycore's horizontal grid (T31, 96 x 48 nodes) is finer than the model's
  (TL31, 64 x 32 nodes), as in the default config, so that the regridding path
  between them is exercised. Both use the same levels. Coordinates are given as
  `fdl.Config`s so that the trainer config remains serializable.
  """
  return dict(
      grid=fdl.Config(coordinates.LonLatGrid.TL31),
      model_ylm_grid=fdl.Config(coordinates.SphericalHarmonicGrid.TL31),
      dycore_grid=fdl.Config(coordinates.LonLatGrid.T31),
      dycore_ylm_grid=fdl.Config(
          coordinates.SphericalHarmonicGrid.with_wavenumbers,
          longitude_wavenumbers=31,
      ),
      model_levels=fdl.Config(coordinates.SigmaLevels.equidistant, 8),
      hidden_size=16,
      num_process_blocks=1,
      cnn_channels=(8,),
  )


def _synthetic_era5(
    grid: coordinates.LonLatGrid,
    times: np.ndarray,
    seed: int = 0,
) -> dict[str, xarray.Dataset]:
  """Returns ERA5-like pressure, surface and precip datasets on `grid`.

  Values are smooth, roughly physical climatologies plus small noise, in the
  units of `xarray_utils.DEFAULT_UNITS_MAPPING`. Like ERA5, sea surface
  temperature and sea ice cover are NaN over land.

  Args:
    grid: horizontal grid of the data.
    times: `datetime64` values of the `time` dimension.
    seed: seed for the noise.
  """
  rng = np.random.default_rng(seed)
  levels = coordinates.PressureLevels.with_era5_levels()
  volume = cx.field(
      np.zeros(levels.shape + grid.shape, np.float32),
      cx.coords.compose(levels, grid),
  ).to_xarray()
  surface = volume.isel(pressure=0, drop=True)
  p = volume.pressure.values[:, np.newaxis, np.newaxis]  # hPa
  lon = np.deg2rad(surface.longitude.values)[:, np.newaxis]
  lat = np.deg2rad(surface.latitude.values)[np.newaxis, :]
  n_time = len(times)

  def _noisy(mean, scale):
    mean = np.asarray(mean, np.float32)
    mean = np.broadcast_to(mean, np.broadcast_shapes(mean.shape, grid.shape))
    noise = rng.normal(size=(n_time,) + mean.shape).astype(np.float32)
    return mean[np.newaxis] + scale * noise

  def _array(values, template):
    return xarray.DataArray(
        np.broadcast_to(values, (n_time,) + template.shape).astype(np.float32),
        dims=('time',) + template.dims,
        coords={'time': times, **template.coords},
    )

  t_surface = 300.0 - 40.0 * np.sin(lat) ** 2
  temperature = np.maximum(t_surface * (p / 1013.25) ** 0.19, 210.0)
  # Hydrostatic geopotential relative to 1013.25 hPa.
  log_p = np.log(np.concatenate([p, np.full_like(p[:1], 1013.25)]))
  t_mid = np.concatenate([temperature, temperature[-1:]])
  layer = 0.5 * (t_mid[1:] + t_mid[:-1]) * (log_p[1:] - log_p[:-1])
  geopotential = _GAS_CONSTANT_DRY_AIR * np.cumsum(layer[::-1], 0)[::-1]
  u = 20.0 * np.cos(lat) * (1.0 - p / 1000.0)
  q = np.maximum(0.015 * (p / 1000.0) ** 3 * np.cos(lat) ** 2, 1e-6)
  pressure_ds = xarray.Dataset({
      'geopotential': _array(_noisy(geopotential, 10.0), volume),
      'temperature': _array(_noisy(temperature, 0.5), volume),
      'u_component_of_wind': _array(_noisy(u, 1.0), volume),
      'v_component_of_wind': _array(_noisy(np.zeros_like(u), 1.0), volume),
      'specific_humidity': _array(np.abs(_noisy(q, 1e-5)), volume),
  })

  land = (np.sin(2 * lon) * np.cos(lat) > 0.3).astype(np.float32)
  ocean = np.where(land > 0.5, np.nan, 1.0)
  sea_ice = np.clip((np.abs(np.rad2deg(lat)) - 60.0) / 20.0, 0.0, 1.0)
  orography = 500.0 * land * np.cos(lat) ** 2
  static_coords = surface.coords
  surface_ds = xarray.Dataset({
      '2m_temperature': _array(_noisy(t_surface - 2.0, 0.5), surface),
      '2m_dewpoint_temperature': _array(_noisy(t_surface - 7.0, 0.5), surface),
      '10m_u_component_of_wind': _array(
          _noisy(5.0 * np.cos(lat), 1.0), surface
      ),
      '10m_v_component_of_wind': _array(
          _noisy(np.zeros_like(t_surface), 1.0), surface
      ),
      'mean_evaporation_rate': _array(
          _noisy(-1.6e-5 * np.cos(lat) ** 2, 1e-6), surface
      ),
      'mean_sea_level_pressure': _array(
          _noisy(np.full_like(t_surface, 101325.0), 100.0), surface
      ),
      'top_net_thermal_radiation': _array(
          _noisy(-8.8e5 + 1e5 * np.cos(lat) ** 2, 1e4), surface
      ),
      'sea_surface_temperature': _array(
          _noisy(t_surface * ocean, 0.1), surface
      ),
      'sea_ice_cover': _array(sea_ice * ocean, surface),
      'land_sea_mask': xarray.DataArray(
          land, coords=static_coords, attrs={'units': 'dimensionless'}
      ),
      'orography': xarray.DataArray(
          orography.astype(np.float32),
          coords=static_coords,
          attrs={'units': 'meter'},
      ),
  })

  precip = 1e-3 * np.cos(lat) ** 2
  precip_ds = xarray.Dataset({
      'total_precipitation_6hr': _array(np.abs(_noisy(precip, 1e-4)), surface),
  })
  return {
      'era5:pressure': pressure_ds,
      'era5:surface': surface_ds,
      'era5:precip': precip_ds,
      'era5:ocean_surface': surface_ds,
  }


def _abstract_batch_from_spec(
    spec: dict[str, dict[str, cx.Coordinate]],
    batch: cx.SizedAxis,
    timedelta: coordinates.TimeDelta,
) -> dict[str, dict[str, cx.Field]]:
  """Constructs abstract shape-only fields matching a stage's data spec."""
  b_td = cx.coords.compose(batch, timedelta)

  def _with_batch_and_td(coord: cx.Coordinate) -> cx.Field:
    td_axis = coord.axes[coord.dims.index('timedelta')]
    coord = cx.coords.replace_axes(coord, td_axis, timedelta)
    return cx.shape_struct_field(cx.coords.compose(batch, coord))

  batch_data = jax.tree.map(_with_batch_and_td, spec, is_leaf=cx.is_coord)
  time_field = cx.field(
      jdt.to_datetime('2000-01-01T00')  # pyrefly: ignore[bad-argument-type]
  ).broadcast_like(b_td)
  time_struct = pytree_utils.shape_structure(time_field)
  flat, empty = pytree_utils.flatten_dict(batch_data)
  flat = {k: time_struct if k.endswith('&time') else v for k, v in flat.items()}
  return pytree_utils.unflatten_dict(flat, empty)


def _batch_from_xarray(
    nested_data: dict[str, xarray.Dataset],
    spec: dict[str, dict[str, cx.Coordinate]],
    batch: cx.SizedAxis,
) -> dict[str, dict[str, cx.Field]]:
  """Reads `spec` from `nested_data` and adds a leading `batch` axis."""
  # A stage's spec holds only coordinates, which `read_from_xarray` accepts, but
  # its parameter is a dict (invariant) of coordinates or specs.
  fields = xarray_utils.read_from_xarray(
      nested_data,
      spec,  # pyrefly: ignore[bad-argument-type]
      strict_matches=False,
  )
  return jax.tree.map(
      lambda f: f.broadcast_like(cx.coords.compose(batch, f.coordinate)),
      fields,
      is_leaf=cx.is_field,
  )


def _rng(batch: cx.SizedAxis, ensemble: cx.SizedAxis) -> cx.Field:
  return cx.field(
      train_utils.batch_and_ensemble_parallel_rng_key(
          batch_size=batch.size,
          ensemble_size=ensemble.size,
          seeds=(0,),
          mesh=None,
      ),
      batch,
      ensemble,
  )


def _rollout(
    model,
    process: nnx.Module,
    stage,
    rng: cx.Field,
    in_data,
    dyn_data,
    *,
    batch: cx.SizedAxis,
    ensemble: cx.SizedAxis,
    outer_steps: int,
    inner_steps: int,
):
  """Assimilates `in_data` and returns processed ensemble observations.

  Mirrors `RolloutTrainer._initialize_vectorized_model` followed by the
  trainer's observe -> advance -> process loop. Observations are made every
  `inner_steps` model timesteps, `outer_steps` times.

  Args:
    model: model to roll out.
    process: `process_observations` module of the trainer.
    stage: train stage that defines the queries.
    rng: random key field with `batch` and `ensemble` axes.
    in_data: batched inputs to assimilate.
    dyn_data: batched dynamic inputs.
    batch: batch axis.
    ensemble: ensemble axis.
    outer_steps: number of observations.
    inner_steps: number of model timesteps between observations.

  Returns:
    Processed observations with `ensemble`, `batch` and `timedelta` axes.
  """
  td = coordinates.TimeDelta(
      model.timestep * inner_steps * np.arange(outer_steps)
  )
  proc_def, proc_state = nnx.split(process)

  def _unroll(model, queries):
    proc = nnx.merge(proc_def, proc_state, copy=True)

    # `nnx.scan` accepts `StateAxes`, which its annotation of `in_axes` omits.
    in_axes = nnx.StateAxes({typing.SimulationVariable: nnx.Carry, ...: None})
    advance = nnx.scan(
        lambda m: m.advance(),
        length=inner_steps,
        in_axes=in_axes,  # pyrefly: ignore[bad-argument-type]
        out_axes=0,
    )

    def _step(m):
      obs = m.observe(queries)
      advance(m)
      return proc(obs)

    scanned = nnx.scan(
        _step,
        length=outer_steps,
        in_axes=in_axes,  # pyrefly: ignore[bad-argument-type]
        out_axes=0,
    )
    return cx.tag(scanned(model), td)

  b_model = model.to_vectorized({
      typing.SimulationVariable: batch,
      typing.DynamicInput: batch,
  })
  b_model.update_dynamic_inputs(dyn_data)
  eb_model = b_model.to_vectorized({typing.SimulationVariable: ensemble})
  eb_model.initialize_random_processes(rng)
  eb_model.assimilate(in_data)
  in_t0 = transforms.NestedTransform(transforms.Isel({'timedelta': 0}))(in_data)
  queries = data_specs.construct_query(in_t0, stage.queries_spec)
  eb = cx.coords.compose(ensemble, batch)
  return eb_model.run_vectorized(_unroll, eb, queries)


def _targets(process: nnx.Module, stage, in_data):
  return process(data_loading.select_targets(in_data, stage.queries_spec))


_EXPECTED_OBSERVATION_KEYS = (
    'era5:pressure',
    'modal_era5:pressure',
    'era5:surface',
    'modal_era5:surface',
    'era5:precip',
    'modal_era5:precip',
)


class DemoHybridAtmosphereConfigTest(absltest.TestCase):

  @pytest.mark.slow
  def test_config_contract_and_rollout_shapes(self):
    data_dir = self.create_tempdir().full_path
    trainer_cfg = demo_hybrid_atmosphere_config.get_config.as_buildable(
        pressure_era5_path=os.path.join(data_dir, 'pressure_era5.zarr'),
        surface_era5_path=os.path.join(data_dir, 'surface_era5.zarr'),
        precip_era5_path=os.path.join(data_dir, 'precip_era5.zarr'),
        ensemble_shards=1,
    )

    # 1. Standalone, model, and full trainer configs round-trip through JSON.
    standalone_model_cfg = (
        demo_hybrid_atmosphere_config.construct_model.as_buildable()
    )
    self.assertIsNotNone(
        serialization.load_json(serialization.dump_json(standalone_model_cfg))
    )
    unsharded_model_cfg = parallelism.update_mesh_properties(
        trainer_cfg.model, mesh=None
    )
    self.assertIsNotNone(
        serialization.load_json(serialization.dump_json(unsharded_model_cfg))
    )
    self.assertIsNotNone(
        serialization.load_json(serialization.dump_json(trainer_cfg))
    )

    # 2. Build core training components and validate data-spec contracts.
    model = fdl.build(trainer_cfg.model)
    train_schedule = fdl.build(trainer_cfg.train_schedule)
    eval_schedule = fdl.build(trainer_cfg.eval_schedule)
    process = fdl.build(trainer_cfg.process_observations)
    self.assertIsNotNone(fdl.build(trainer_cfg.optimization_config))
    self.assertEqual(sum(s.duration for s in train_schedule.stages), 25_000)

    for schema in [*train_schedule.stages, *eval_schedule.stages]:
      data_specs.validate_inputs(schema.inputs_spec, model.inputs_spec)
      data_specs.validate_inputs(
          schema.dynamic_inputs_spec, model.dynamic_inputs_spec
      )
    stage = train_schedule.stages[0]

    # 3. Trace assimilate -> unroll -> process -> loss & evals via eval_shape.
    batch = cx.SizedAxis('batch', 1)
    ensemble = cx.SizedAxis('ensemble', 2)
    outer_steps = 2
    td = coordinates.TimeDelta(model.timestep * np.arange(outer_steps))
    in_data = _abstract_batch_from_spec(stage.inputs_spec, batch, td)
    dyn_data = _abstract_batch_from_spec(stage.dynamic_inputs_spec, batch, td)

    def _predict(model, rng, in_data, dyn_data):
      return _rollout(
          model,
          process,
          stage,
          rng,
          in_data,
          dyn_data,
          batch=batch,
          ensemble=ensemble,
          outer_steps=outer_steps,
          inner_steps=1,
      )

    predictions_struct = nnx.eval_shape(
        _predict, model, _rng(batch, ensemble), in_data, dyn_data
    )
    targets_struct = nnx.eval_shape(
        lambda x: _targets(process, stage, x), in_data
    )
    self.assertCountEqual(predictions_struct.keys(), _EXPECTED_OBSERVATION_KEYS)

    loss_struct = nnx.eval_shape(
        stage.loss.evaluate_total, predictions_struct, targets_struct
    )
    self.assertEqual(loss_struct.shape, ())

    evals = eval_schedule.stages[0].metrics_evaluator
    assert evals is not None
    evals_struct = nnx.eval_shape(
        evals.evaluate_metrics, predictions_struct, targets_struct
    )
    expected_eval_keys = {
        f'{metric}_P{level}_{lead}h'
        for metric, level, lead in itertools.product(
            ('rmse', 'crps'), (200, 500, 850), (12, 24, 48, 72, 168)
        )
    }
    self.assertSetEqual(
        set(evals_struct['era5:pressure'].keys()), expected_eval_keys
    )

  @pytest.mark.slow
  def test_tiny_model_rollout_and_loss_are_finite(self):
    tiny = _tiny_model_kwargs()
    data_dir = self.create_tempdir().full_path
    trainer_cfg = demo_hybrid_atmosphere_config.get_config.as_buildable(
        pressure_era5_path=os.path.join(data_dir, 'pressure_era5.zarr'),
        surface_era5_path=os.path.join(data_dir, 'surface_era5.zarr'),
        precip_era5_path=os.path.join(data_dir, 'precip_era5.zarr'),
        ensemble_shards=1,
        **tiny,
    )
    # Sharding is covered by the end-to-end training test.
    unsharded = lambda cfg: parallelism.update_mesh_properties(cfg, mesh=None)
    model = fdl.build(unsharded(trainer_cfg.model))
    process = fdl.build(unsharded(trainer_cfg.process_observations))
    stage = fdl.build(trainer_cfg.train_schedule).stages[0]

    # The first stage observes at 0h and 6h, i.e. every 6 model timesteps.
    times = pd.date_range('2000-01-01', periods=7, freq='h').values
    all_data = _synthetic_era5(fdl.build(tiny['grid']), times)
    window = {k: v.sel(time=times[::6]) for k, v in all_data.items()}
    batch = cx.SizedAxis('batch', 1)
    ensemble = cx.SizedAxis('ensemble', 2)
    in_data = _batch_from_xarray(window, stage.inputs_spec, batch)
    dyn_data = _batch_from_xarray(window, stage.dynamic_inputs_spec, batch)
    targets = _targets(process, stage, in_data)

    # Gradients are covered by the end-to-end training test, which compiles
    # them anyway; differentiating here too would double the test time.
    @nnx.jit
    def _predict_and_loss(model, rng, in_data, dyn_data, targets):
      predictions = _rollout(
          model,
          process,
          stage,
          rng,
          in_data,
          dyn_data,
          batch=batch,
          ensemble=ensemble,
          outer_steps=2,
          inner_steps=6,
      )
      loss = stage.loss.evaluate_total(predictions, targets)
      return predictions, loss.data

    predictions, loss = _predict_and_loss(
        model, _rng(batch, ensemble), in_data, dyn_data, targets
    )

    self.assertCountEqual(predictions.keys(), _EXPECTED_OBSERVATION_KEYS)
    for key in ('era5:pressure', 'era5:surface', 'era5:precip'):
      with self.subTest(key):
        self.assertCountEqual(predictions[key].keys(), targets[key].keys())
        for name, field in predictions[key].items():
          self.assertSequenceEqual(
              field.dims, ('ensemble',) + targets[key][name].dims, msg=name
          )
          self.assertTrue(np.all(np.isfinite(field.data)), msg=name)
    self.assertTrue(np.isfinite(loss), msg=loss)

  # Compiling the (rematerialized) train step and the eval functions takes
  # several minutes on CPU.
  @pytest.mark.slow
  def test_run_training_end_to_end(self):
    tiny = _tiny_model_kwargs()
    tmp_dir = self.create_tempdir().full_path
    times = pd.date_range('2000-01-01', periods=32, freq='6h').values
    datasets = _synthetic_era5(fdl.build(tiny['grid']), times)
    paths = {}
    for key in ('era5:pressure', 'era5:surface', 'era5:precip'):
      paths[key] = os.path.join(tmp_dir, key.replace(':', '_') + '.zarr')
      datasets[key].to_zarr(paths[key])

    trainer_cfg = demo_hybrid_atmosphere_config.get_config.as_buildable(
        pressure_era5_path=paths['era5:pressure'],
        surface_era5_path=paths['era5:surface'],
        precip_era5_path=paths['era5:precip'],
        ensemble_shards=2,
        train_unroll_lengths_in_hours=(6,),
        train_stage_durations=(1,),
        train_time_slice=('2000-01-01', '2000-01-04'),
        eval_time_slice=('2000-01-05', '2000-01-08'),
        calibration_time_slice=('2000-01-01', '2000-01-02'),
        calibration_batch_count=1,
        eval_unroll_length_in_hours=12,
        eval_lead_times_in_hours=(12,),
        eval_cadence=1,
        # Small enough that each sample is its own block, so that all data
        # shards (one per device) get samples from the few available times.
        shuffle_buffer_size=1,
        **tiny,
    )
    # Save the final step, so that trained parameters can be compared.
    trainer_cfg.checkpoint_config.save_interval_steps = 1
    experiment_dir = os.path.join(tmp_dir, 'experiment')
    rollout_training.run_training(trainer_cfg, experiment_dir=experiment_dir)

    metrics_dir = os.path.join(experiment_dir, 'metrics')
    with open(os.path.join(metrics_dir, 'metrics_000001.json')) as f:
      metrics = json.load(f)
    self.assertTrue(np.isfinite(metrics['train']['loss.total']))
    expected_eval_keys = {
        f'eval.era5:pressure.{metric}_P{level}_12h/{var}'
        for metric, level, var in itertools.product(
            ('rmse', 'crps'),
            (200, 500, 850),
            demo_hybrid_atmosphere_config.CORE_PRESSURE_VARS,
        )
    }
    for section in ('eval', 'eval_ema'):
      self.assertContainsSubset(expected_eval_keys, metrics[section].keys())
      for key in expected_eval_keys:
        self.assertTrue(np.isfinite(metrics[section][key]), msg=key)

    # The checkpointed model config loads, and one step changed parameters.
    checkpoints_dir = os.path.join(experiment_dir, 'checkpoints')

    def _restored_params(step):
      model = checkpointing.model_from_training_checkpoint(
          checkpoints_dir, step=step, use_ema_params=False
      )
      return jax.tree.leaves(nnx.state(model, nnx.Param))

    initial, trained = _restored_params(0), _restored_params(1)
    self.assertLen(trained, len(initial))
    self.assertTrue(all(np.all(np.isfinite(x)) for x in trained))
    self.assertTrue(
        any(not np.array_equal(x, y) for x, y in zip(initial, trained))
    )

    # Re-running restores the final checkpoint and returns without training.
    rollout_training.run_training(trainer_cfg, experiment_dir=experiment_dir)
    self.assertCountEqual(
        os.listdir(metrics_dir),
        ['metrics_000000.json', 'metrics_000001.json'],
    )


if __name__ == '__main__':
  jax.config.update('jax_traceback_filtering', 'off')
  absltest.main()
