"""Tests for `reference_model`."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import reference_model
from neuralgcm.plus import test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import pytest
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import feature_transforms
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import typing


def _assert_fields_equal(test, actual, expected):
  test.assertEqual(set(actual), set(expected))
  for k in expected:
    test.assertEqual(actual[k].coordinate, expected[k].coordinate, msg=k)
    np.testing.assert_array_equal(actual[k].data, expected[k].data, err_msg=k)


def _queries() -> typing.Queries:
  grid = demo_test_utils.grids().model.lon_lat_grid
  pressure = cx.coords.compose(
      coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS), grid
  )
  return {
      'era5:pressure': {k: pressure for k in demo.CORE_PRESSURE_VARS},
      'era5:surface': {k: grid for k in demo.CORE_SURFACE_VARS},
      'era5:precip': {
          f'{k}_6hr': grid for k in ('total_precipitation', 'total_evaporation')
      },
  }


class ReferenceModelTest(absltest.TestCase):

  @pytest.mark.slow
  def test_matches_demo_model(self):
    demo_model = demo_test_utils.calibrated_reference_model()
    model = demo_test_utils.yaml_reference_model(demo_model)

    time = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(
            demo_test_utils.grids().model.lon_lat_grid,
            coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS),
            time,
        )
    }
    forcings = demo_test_utils.forcings()
    rng = cx.field(jax.random.key(42))
    for m in (model, demo_model):
      demo_test_utils.init_reference_random_processes(m, rng)
      m.update_dynamic_inputs(forcings)
      m.assimilate(inputs)
    _assert_fields_equal(
        self, model.prognostics.get_value(), demo_model.prognostics.get_value()
    )
    queries = _queries()
    for step in range(2):
      with self.subTest(step=step):
        model.advance()
        demo_model.advance()
        _assert_fields_equal(
            self,
            model.prognostics.get_value(),
            demo_model.prognostics.get_value(),
        )
        actual = model.observe(queries)
        expected = demo_model.observe(queries)
        for k in queries:
          _assert_fields_equal(self, actual[k], expected[k])

  def test_shares_modules_as_demo_model(self):
    model = reference_model.build(
        demo_test_utils.model_config(),
        parallelism.Mesh(),
        demo_test_utils.model_data(),
        nnx.Rngs(0),
    )

    def modules(key, module_type):
      return module_utils.retrieve_subclass_modules(
          model.operators[key], module_type
      )

    with self.subTest('observation randomness'):
      [pressure] = modules(
          'era5:pressure', feature_transforms.RandomnessFeatures
      )
      [surface] = modules('era5:surface', feature_transforms.RandomnessFeatures)
      self.assertIs(pressure, surface)
    with self.subTest('water budget'):
      [constraint] = modules(
          'era5:surface', atm_transforms.ConstrainWaterBudget
      )
      self.assertIs(
          constraint.p_plus_e_diagnostic, model.tendency_diagnostics['p_plus_e']
      )
    with self.subTest('precipitation operator'):
      [values] = modules(
          'era5:precip', feature_transforms.DiagnosticValueFeatures
      )
      self.assertIs(
          values.diagnostic_module,
          model.tendency_diagnostics['precip_and_evap'],
      )

  def test_water_budget_needs_p_plus_e_diagnostic(self):
    config = demo_test_utils.model_config()
    config.tendency_diagnostics = {}
    with self.assertRaisesRegex(ValueError, 'precipitation_plus_evaporation'):
      reference_model.build(
          config,
          parallelism.Mesh(),
          demo_test_utils.model_data(),
          nnx.Rngs(0),
      )


if __name__ == '__main__':
  absltest.main()
