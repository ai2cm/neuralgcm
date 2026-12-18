"""Tests for column network settings derived from input shapes."""

from absl.testing import absltest
import coordax as cx
from neuralgcm.plus import column_networks
from neuralgcm.plus import demo_test_utils
from terrax.core import transforms


class ColumnNetworkSettingsTest(absltest.TestCase):

  def test_concat_dims(self):
    grids = demo_test_utils.grids()
    grid, levels = grids.model.lon_lat_grid, grids.levels
    sized = cx.SizedAxis('channel_axis', 3)
    shapes = {
        'a': cx.shape_struct_field(cx.coords.compose(levels, grid)),
        'b': cx.shape_struct_field(cx.coords.compose(sized, grid)),
        'c': cx.shape_struct_field(grid),
    }
    self.assertEqual(
        column_networks.concat_dims(shapes),
        tuple(sorted(levels.dims + ('channel_axis',))),
    )
    self.assertEqual(
        column_networks.concat_dims(shapes, levels), ('channel_axis',)
    )

  def test_stream_norm_skips_exact_keys(self):
    grid = demo_test_utils.grids().model.lon_lat_grid
    shapes = {k: cx.shape_struct_field(grid) for k in ('grf', 'grf_extra', 'x')}
    norm = column_networks.stream_norm(shapes, (), skip={'grf'})
    self.assertIsInstance(norm, transforms.StreamNorm)
    self.assertEqual(
        set(norm.stream_norm.means.get_value()), {'grf_extra', 'x'}
    )


if __name__ == '__main__':
  absltest.main()
