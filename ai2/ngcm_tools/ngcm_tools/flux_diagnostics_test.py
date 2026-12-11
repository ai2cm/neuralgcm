"""Tests for the learned flux diagnostics."""

import tempfile

from absl.testing import absltest
import coordax as cx
import fiddle as fdl
from fiddle.experimental import serialization
from flax import nnx
import jax_datetime as jdt
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from ngcm_tools import demo_config
from ngcm_tools import era5
from ngcm_tools import flux_diagnostics as fd
import numpy as np
from terrax.core import coordinates
import xarray

_KEY = fd.FLUX_DATA_KEY
_PATH = 'gs://bucket/fluxes.zarr'


def _config(**extras):
  overrides = {'ensemble_shards': 1, **extras}
  return demo_config.build_config(
      'unused', *demo_config.split_overrides(overrides)
  )


def _params(model) -> dict[str, np.ndarray]:
  return {
      '/'.join(map(str, path)): np.asarray(v.get_value())
      for path, v in nnx.to_flat_state(nnx.state(model, nnx.Param))
  }


class OpenFluxTargetsTest(absltest.TestCase):

  def test_derives_the_fluxes_positive_in_their_direction(self):
    era5_fields = {
        'surface_solar_radiation_downwards': 200.0,
        'surface_net_solar_radiation': 170.0,
        'surface_thermal_radiation_downwards': 340.0,
        'surface_net_thermal_radiation': -60.0,
        'toa_incident_solar_radiation': 340.0,
        'top_net_solar_radiation': 240.0,
        'top_net_thermal_radiation': -240.0,
        'surface_latent_heat_flux': -80.0,
        'surface_sensible_heat_flux': -20.0,
    }
    dims = ('time', 'longitude', 'latitude')
    shape = (3, 4, 2)
    source = xarray.Dataset(
        {
            k: (dims, np.full(shape, v, np.float32))
            for k, v in era5_fields.items()
        },
        coords={
            'time': np.arange(3) * np.timedelta64(6, 'h') + np.datetime64(
                '2000-01-01'
            ),
            'longitude': np.arange(4.0),
            'latitude': np.arange(2.0),
        },
    )
    with tempfile.TemporaryDirectory() as tmp:
      source.to_zarr(f'{tmp}/store.zarr')
      targets = fd.open_flux_targets(f'{tmp}/store.zarr').compute()
    self.assertEqual(tuple(targets.data_vars), fd.FLUX_VARS)
    expected = {
        'DSWRFsfc': 200.0,
        'DLWRFsfc': 340.0,
        'USWRFsfc': 30.0,
        'ULWRFsfc': 400.0,
        'USWRFtoa': 100.0,
        'ULWRFtoa': 240.0,
        'LHTFLsfc': 80.0,
        'SHTFLsfc': 20.0,
    }
    for name, value in expected.items():
      with self.subTest(name):
        self.assertEqual(targets[name].dims, dims)
        self.assertEqual(targets[name].dtype, np.float32)
        np.testing.assert_array_equal(targets[name].values, value)


class ConfigTest(absltest.TestCase):

  def test_without_flux_path_the_config_is_the_demos(self):
    expected = demo.get_config.as_buildable(
        experiment_dir='unused', ensemble_shards=1, **era5.STORES
    )
    self.assertEqual(_config(), expected)

  def test_serializes(self):
    # as rollout_training saves the model config with the checkpoints
    config = _config(flux_era5_path=_PATH)
    serialization.dump_json(config.model)
    serialization.dump_json(config)

  def test_flux_loss_weight_needs_flux_path(self):
    with self.assertRaisesRegex(ValueError, 'flux_era5_path'):
      demo_config.split_overrides({'flux_loss_weight': 0.5})

  def test_adds_the_fluxes_and_keeps_the_rest(self):
    plain = _config()
    config = _config(flux_era5_path=_PATH, flux_loss_weight=0.5)
    [loss] = {id(s.loss): s.loss for s in config.train_schedule.stages}.values()
    self.assertEqual(
        loss.evaluator_weights,
        plain.train_schedule.stages[0].loss.evaluator_weights
        | {_KEY: 0.5, f'modal_{_KEY}': 0.5},
    )
    for plain_stage, stage in zip(
        plain.train_schedule.stages, config.train_schedule.stages
    ):
      for spec in ('inputs_spec', 'queries_spec'):
        with self.subTest(spec):
          self.assertEqual(
              getattr(stage, spec),
              getattr(plain_stage, spec)
              | {
                  _KEY: fd._flux_spec(getattr(stage, spec)['era5:precip'])  # pylint: disable=protected-access
              },
          )
          self.assertContainsSubset(fd.FLUX_VARS, getattr(stage, spec)[_KEY])
    self.assertEqual(
        set(config.process_observations.__arguments__[0]),
        set(plain.process_observations.__arguments__[0])
        | {_KEY, f'modal_{_KEY}'},
    )
    self.assertEqual(
        config.data_loader.all_data,
        plain.data_loader.all_data
        | {_KEY: fdl.Config(fd.open_flux_targets, _PATH)},
    )
    [eval_schema] = config.eval_schedule.stages
    flux_eval = eval_schema.metrics_evaluator.evaluators[_KEY]
    self.assertEqual(
        set(flux_eval.metrics),
        {f'rmse_{h}h' for h in (12, 24, 48, 72, 168)},
    )
    self.assertIn(_KEY, eval_schema.inputs_spec)
    self.assertIn(_KEY, eval_schema.queries_spec)
    self.assertEqual(
        {k: config.model.units_mapping[k] for k in fd.FLUX_VARS},
        {k: fd.FLUX_UNITS for k in fd.FLUX_VARS},
    )


class ModelTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.plain = fdl.build(_config().model)
    cls.model = fdl.build(_config(flux_era5_path=_PATH).model)

  def test_head_adds_only_new_parameters(self):
    plain, with_head = _params(self.plain), _params(self.model)
    self.assertContainsSubset(plain, with_head)
    for name, value in plain.items():
      np.testing.assert_array_equal(with_head[name], value, err_msg=name)
    new = set(with_head) - set(plain)
    self.assertNotEmpty(new)
    for name in new:
      self.assertStartsWith(name, f'operators/{_KEY}/')

  def test_head_averages_its_hourly_values_over_6_hours(self):
    # its own model, since this replaces the head's operator
    model = fdl.build(_config(flux_era5_path=_PATH).model)
    head = model.tendency_diagnostics[fd.FLUX_HEAD_KEY]
    grid = coordinates.LonLatGrid.TL63()

    class Hourly(nnx.Module):
      """Observes 10, 20, 30, ... W m**-2, one value per call."""

      def __init__(self):
        self.calls = 0

      def observe(self, inputs, query):
        del inputs
        self.calls += 1
        return {
            k: cx.field(np.full(grid.shape, 10.0 * self.calls), grid)
            for k in query
        }

    head.extract.observation_operator = Hourly()
    head.reset_diagnostic_state()
    one_hour = {'timedelta': jdt.to_timedelta(np.timedelta64(1, 'h'))}
    for _ in range(8):  # hours 3..8 make the last 6-hour interval
      head({}, prognostics={})
      head.advance_clock(one_hour)
    values = head.diagnostic_values()
    self.assertEqual(set(values), set(fd.FLUX_VARS))
    for name, value in values.items():
      np.testing.assert_allclose(
          value.data, np.mean(10.0 * np.arange(3, 9)), err_msg=name
      )


if __name__ == '__main__':
  absltest.main()
