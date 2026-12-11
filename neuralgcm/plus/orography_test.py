"""Tests for orography built from data."""

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import numpy as np
from neuralgcm.plus import orography
from neuralgcm.plus import test_utils
from terrax.core import orographies


class OrographyConfigTest(parameterized.TestCase):

  @parameterized.product(
      separate_dycore=[False, True], correction_scale=[None, 63.71]
  )
  def test_matches_reference_calibration(
      self, separate_dycore, correction_scale
  ):
    # The reference builds orography modules with placeholder values, then a
    # calibrator calls `update_from_xarray` with the model grid as data grid.
    grids = test_utils.small_grids(separate_dycore)
    data = test_utils.model_data(grids.model.lon_lat_grid)
    built = orography.OrographyConfig(correction_scale=correction_scale).build(
        grids, data, test_utils.SIM_UNITS, nnx.Rngs(0)
    )

    pairs = ((grids.model, built.model), (grids.dycore, built.dycore))
    for ylm_map, module in pairs:
      if correction_scale is None:
        expected = orographies.ModalOrography(
            ylm_map=ylm_map, mem_layout='2d', rngs=nnx.Rngs(0)
        )
        self.assertNotIsInstance(
            module, orographies.ModalOrographyWithCorrection
        )
      else:
        expected = orographies.ModalOrographyWithCorrection(
            ylm_map=ylm_map,
            correction_scale=correction_scale,
            correction_initializer=nnx.initializers.zeros_init(),
            mem_layout='2d',
            rngs=nnx.Rngs(0),
        )
        self.assertIsInstance(module, orographies.ModalOrographyWithCorrection)
      expected.update_from_xarray(
          test_utils.orography_dataset(grids.model.lon_lat_grid),
          sim_units=test_utils.SIM_UNITS,
          data_ylm_map=grids.model,
      )
      actual_values = np.asarray(module.modal_orography.data)
      self.assertGreater(np.abs(actual_values).max(), 0.0)
      np.testing.assert_array_equal(
          actual_values, expected.modal_orography.data
      )

  def test_shared_grid_shares_module(self):
    grids = test_utils.small_grids(separate_dycore=False)
    built = orography.OrographyConfig().build(
        grids,
        test_utils.model_data(grids.model.lon_lat_grid),
        test_utils.SIM_UNITS,
        nnx.Rngs(0),
    )
    self.assertIs(built.dycore, built.model)

  def test_separate_grid_has_separate_module(self):
    grids = test_utils.small_grids(separate_dycore=True)
    built = orography.OrographyConfig().build(
        grids,
        test_utils.model_data(grids.model.lon_lat_grid),
        test_utils.SIM_UNITS,
        nnx.Rngs(0),
    )
    self.assertIsNot(built.dycore, built.model)
    self.assertEqual(built.dycore.ylm_map, grids.dycore)
    self.assertEqual(built.model.ylm_map, grids.model)

  def test_data_on_wrong_grid_raises(self):
    grids = test_utils.small_grids(separate_dycore=True)
    data = test_utils.model_data(grids.dycore.lon_lat_grid)
    with self.assertRaisesRegex(ValueError, 'does not match'):
      orography.OrographyConfig().build(
          grids, data, test_utils.SIM_UNITS, nnx.Rngs(0)
      )


if __name__ == '__main__':
  absltest.main()
