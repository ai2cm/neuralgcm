"""Tests for forcing reads."""

from absl.testing import absltest
import coordax as cx
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import forcings
from terrax.core import transforms


class ForcingsTest(absltest.TestCase):

  def test_reads_of_one_dataset_are_merged(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    reads = [
        forcings.ForcingRead('ocean', {'sst': grid}),
        forcings.ForcingRead('ocean', {'sst': grid, 'ice': grid}),
    ]
    self.assertEqual(
        set(forcings.forcing_shapes(reads)['ocean']), {'sst', 'ice'}
    )

  def test_read_on_two_coordinates_raises(self):
    grids = demo_test_utils.grids()
    reads = [
        forcings.ForcingRead('ocean', {'sst': grids.model.lon_lat_grid}),
        forcings.ForcingRead('ocean', {'sst': grids.dycore.lon_lat_grid}),
    ]
    with self.assertRaisesRegex(ValueError, "'sst' of 'ocean' is read on"):
      forcings.forcings_spec(reads)

  def test_forced_feature_with_input_of_forcing_name_raises(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    read = forcings.ForcingRead('ocean', {'sst': grid})
    feature = features.ForcedInputsFeature(transforms.Identity(), read)
    value = cx.field(np.zeros(grid.shape), grid)
    with self.assertRaisesRegex(ValueError, r"\['sst'\] of 'ocean'"):
      feature({'sst': value}, {'ocean': {'sst': value}}, {})


if __name__ == '__main__':
  absltest.main()
