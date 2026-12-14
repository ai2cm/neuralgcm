"""Trains the flux heads on a frozen model end to end, on synthetic data.

The model is the demo config's (TL63), on a few days of synthetic ERA5-like
stores, a 6-hour unroll and a couple of steps per run, on CPU. First the model
without the fluxes trains, so there is a checkpoint to freeze; then the flux
heads train on top of it (`flux_diagnostics.freeze_all_but_flux_heads`), and the
test checks that every variable but the heads' is bitwise the checkpoint's.

It takes about 35 minutes on a 10-core CPU, so it runs only with
NGCM_TOOLS_SLOW_TESTS=1:

  NGCM_TOOLS_SLOW_TESTS=1 make test_ai2 PYTEST_ARGS=-k=FrozenFluxHeads
"""

import os
import tempfile

from absl.testing import absltest
import fiddle as fdl
from flax import nnx
import jax
from neuralgcm.training import rollout_training
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from ngcm_tools import flux_diagnostics as fd
import numpy as np
from terrax.core import coordinates
from terrax.training import checkpointing
import xarray

_TIMES = np.arange(
    np.datetime64('2000-01-01T00'),
    np.datetime64('2000-01-05T00'),
    np.timedelta64(6, 'h'),
).astype('datetime64[ns]')
_TRAIN = ('2000-01-01', '2000-01-02')
_EVAL = ('2000-01-03', '2000-01-04')
_STEPS = 3  # per run
# as in the ERA5 stores
_UNITS = {
    'geopotential': 'm**2 s**-2',
    'temperature': 'K',
    'u_component_of_wind': 'm s**-1',
    'v_component_of_wind': 'm s**-1',
    'specific_humidity': 'kg kg**-1',
    '2m_temperature': 'K',
    '2m_dewpoint_temperature': 'K',
    '10m_u_component_of_wind': 'm s**-1',
    '10m_v_component_of_wind': 'm s**-1',
    'mean_evaporation_rate': 'kg m**-2 s**-1',
    'mean_sea_level_pressure': 'Pa',
    'top_net_thermal_radiation': 'J m**-2',
    'sea_surface_temperature': 'K',
    'sea_ice_cover': '(0 - 1)',
    'geopotential_at_surface': 'm**2 s**-2',
    'land_sea_mask': '(0 - 1)',
    'total_precipitation_6hr': 'm',
    'level': 'Hectopascal(hPa)',
}


def _write_stores(directory: str) -> dict[str, str]:
  """Synthetic ERA5-like stores for the demo config, and the flux store."""
  rng = np.random.default_rng(0)
  grid = coordinates.LonLatGrid.TL63()
  lon = np.asarray(grid.fields['longitude'].data)
  lat = np.asarray(grid.fields['latitude'].data)
  level = np.asarray(coordinates.PressureLevels.with_era5_levels().centers)
  coords = {'time': _TIMES, 'longitude': lon, 'latitude': lat}
  nt, nx, ny = len(_TIMES), len(lon), len(lat)

  def surface(mean, scale):
    return (
        ('time', 'longitude', 'latitude'),
        (mean + scale * rng.standard_normal((nt, nx, ny))).astype(np.float32),
    )

  # a dry, resting, isothermal-in-the-stratosphere standard atmosphere
  temperature = np.maximum(288.0 * (level / 1013.25) ** 0.19, 216.0)
  geopotential = 287.0 * 288.0 * np.log(1013.25 / level)
  columns = {
      'temperature': (temperature, 1.0),
      'geopotential': (geopotential, 10.0),
      'u_component_of_wind': (np.zeros_like(level), 1.0),
      'v_component_of_wind': (np.zeros_like(level), 1.0),
      'specific_humidity': (1e-3 * (level / 1000.0) ** 3, 1e-5),
  }
  pressure = xarray.Dataset(
      {
          name: (
              ('time', 'level', 'longitude', 'latitude'),
              (
                  mean[None, :, None, None]
                  + scale * rng.standard_normal((nt, len(level), nx, ny))
              ).astype(np.float32),
          )
          for name, (mean, scale) in columns.items()
      },
      coords=coords | {'level': level},
  )
  land = (np.abs(lat)[None, :] > 50) & (lon[:, None] < 90)
  surface_ds = xarray.Dataset(
      {
          '2m_temperature': surface(285.0, 1.0),
          '2m_dewpoint_temperature': surface(278.0, 1.0),
          '10m_u_component_of_wind': surface(0.0, 1.0),
          '10m_v_component_of_wind': surface(0.0, 1.0),
          'mean_evaporation_rate': surface(-3e-5, 1e-6),
          'mean_sea_level_pressure': surface(101325.0, 100.0),
          'top_net_thermal_radiation': surface(-240.0 * 3600, 3600.0),
          'sea_surface_temperature': surface(290.0, 1.0),
          'sea_ice_cover': surface(0.0, 0.0),
          'geopotential_at_surface': (
              ('longitude', 'latitude'),
              np.where(land, 1000.0, 0.0).astype(np.float32),
          ),
          'land_sea_mask': (
              ('longitude', 'latitude'),
              land.astype(np.float32),
          ),
      },
      coords=coords,
  )
  precip = xarray.Dataset(
      {'total_precipitation_6hr': surface(1e-3, 1e-4)}, coords=coords
  )
  fluxes = xarray.Dataset(
      {
          'surface_solar_radiation_downwards': surface(190.0, 20.0),
          'surface_net_solar_radiation': surface(165.0, 20.0),
          'surface_thermal_radiation_downwards': surface(340.0, 20.0),
          'surface_net_thermal_radiation': surface(-58.0, 10.0),
          'toa_incident_solar_radiation': surface(340.0, 20.0),
          'top_net_solar_radiation': surface(240.0, 20.0),
          'top_net_thermal_radiation': surface(-240.0, 10.0),
          'surface_latent_heat_flux': surface(-80.0, 10.0),
          'surface_sensible_heat_flux': surface(-16.0, 5.0),
      },
      coords=coords,
  )
  paths = {}
  for name, ds in {
      'pressure_era5_path': pressure,
      'surface_era5_path': surface_ds,
      'precip_era5_path': precip,
      'flux': fluxes,
  }.items():
    for key, units in _UNITS.items():
      if key in ds.variables:
        ds[key].attrs['units'] = units
    paths[name] = os.path.join(directory, f'{name}.zarr')
    ds.to_zarr(paths[name])
  return paths


def _config(stores: dict[str, str], experiment_dir: str) -> fdl.Config:
  config = demo.get_config.as_buildable(
      experiment_dir=experiment_dir,
      pressure_era5_path=stores['pressure_era5_path'],
      surface_era5_path=stores['surface_era5_path'],
      precip_era5_path=stores['precip_era5_path'],
      ensemble_shards=1,
      train_unroll_lengths_in_hours=(6,),
      train_stage_durations=(_STEPS,),
      train_time_slice=_TRAIN,
      eval_time_slice=_EVAL,
      calibration_time_slice=_TRAIN,
      calibration_batch_count=1,
      eval_unroll_length_in_hours=12,
      eval_lead_times_in_hours=(12,),
      eval_cadence=1000,
      num_eval_batches=0,
      shuffle_buffer_size=1024**2,
  )
  return config


def _flat(state) -> dict[str, list[np.ndarray]]:
  return {
      '/'.join(map(str, path)): [
          np.asarray(getattr(leaf, 'data', leaf))
          for leaf in jax.tree.leaves(v.get_value())
      ]
      for path, v in nnx.to_flat_state(state)
  }


def _restore(checkpoints_dir: str, step: int, use_ema_params: bool):
  model = checkpointing.model_from_training_checkpoint(
      checkpoints_dir, step=step, use_ema_params=use_ema_params
  )
  return model


@absltest.skipUnless(
    os.environ.get('NGCM_TOOLS_SLOW_TESTS'), 'slow; set NGCM_TOOLS_SLOW_TESTS=1'
)
class FrozenFluxHeadsTrainingTest(absltest.TestCase):

  def test_only_the_heads_train(self):
    tmp = self.enter_context(tempfile.TemporaryDirectory())
    stores = _write_stores(tmp)

    core_dir = os.path.join(tmp, 'core')
    rollout_training.run_training(_config(stores, core_dir))
    core_checkpoints = os.path.join(core_dir, 'checkpoints')

    heads_dir = os.path.join(tmp, 'heads')
    config = _config(stores, heads_dir)
    fd.add_flux_diagnostics(config, stores['flux'], stop_gradient_inputs=True)
    fd.freeze_all_but_flux_heads(config, core_checkpoints, _STEPS)
    rollout_training.run_training(config)
    heads_checkpoints = os.path.join(heads_dir, 'checkpoints')

    persistent = fd.PERSISTENT
    core = _flat(
        nnx.state(_restore(core_checkpoints, _STEPS, True), persistent)
    )
    fresh = _flat(nnx.state(fdl.build(config.model), persistent))
    for use_ema_params in (False, True):
      trained = _flat(
          nnx.state(
              _restore(heads_checkpoints, _STEPS, use_ema_params), persistent
          )
      )
      heads = {k for k in trained if fd.FLUX_DATA_KEY in k}
      self.assertEqual(set(trained) - heads, set(core))
      for name, values in core.items():
        for value, expected in zip(trained[name], values, strict=True):
          np.testing.assert_array_equal(
              value, expected, err_msg=f'{use_ema_params=} {name}'
          )
      kernels = [k for k in heads if k.endswith('kernel')]
      self.assertNotEmpty(kernels)
      for name in kernels:
        with self.subTest(name=name, use_ema_params=use_ema_params):
          self.assertTrue(np.all(np.isfinite(trained[name][0])))
          self.assertFalse(
              np.array_equal(trained[name][0], fresh[name][0]),
              msg='the head did not train',
          )


if __name__ == '__main__':
  absltest.main()
