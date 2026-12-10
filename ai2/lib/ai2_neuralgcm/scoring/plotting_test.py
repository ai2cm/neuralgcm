"""Bias maps drawn as ACE draws its maps."""

from absl.testing import absltest
import matplotlib.colors
import numpy as np
import xarray

from ai2_neuralgcm.scoring import plotting

LONGITUDES = np.arange(0.0, 360.0, 22.5)  # 16
LATITUDES = np.array([-60.0, -20.0, 20.0, 60.0])


def _bias(values: np.ndarray) -> xarray.DataArray:
  return xarray.DataArray(
      values,
      dims=['longitude', 'latitude'],
      coords={'longitude': LONGITUDES, 'latitude': LATITUDES},
      attrs={'units': 'K'},
  )


def _pixels(bias: xarray.DataArray, limit: float, upscale: int) -> np.ndarray:
  figure, _ = plotting.plot_bias_map(
      bias, limit, 'temperature', 24, upscale=upscale
  )
  return np.asarray(plotting.to_png(figure).convert('RGB'))


class PlotBiasMapTest(absltest.TestCase):

  def test_is_the_upscaled_grid_and_its_colorbar_in_pixels(self):
    pixels = _pixels(_bias(np.zeros((16, 4))), limit=1.0, upscale=4)
    width = 16 * 4
    colorbar = max(1, int(0.025 * width))
    self.assertEqual(pixels.shape, (4 * 4, width + 2 * colorbar, 3))

  def test_draws_north_up_on_the_fixed_scale_whatever_the_data(self):
    values = np.zeros((16, 4))
    values[:, -1] = 1.0  # the northernmost row at the limit
    for scale in (1.0, 1e3):
      pixels = _pixels(_bias(scale * values), limit=1.0, upscale=2)
      top, bottom = pixels[0, 0], pixels[-1, 0]
      red = (
          np.array(
              matplotlib.colors.to_rgb(matplotlib.colormaps['RdBu_r'](1.0))
          )
          * 255
      )
      np.testing.assert_allclose(top, red, atol=2)
      self.assertGreater(int(bottom.min()), 240)  # zero is near white

  def test_rolls_longitude_by_aces_5_points(self):
    values = np.zeros((16, 4))
    values[0] = 1.0  # longitude 0
    pixels = _pixels(_bias(values), limit=1.0, upscale=1)
    reddest_column = int(np.argmin(pixels[0, :16, 2]))
    self.assertEqual(reddest_column, plotting.ROLL_LON_PIXELS)

  def test_captions_the_limits_and_the_datas_range(self):
    values = np.linspace(-5.0, 2.0, 64).reshape(16, 4)
    _, caption = plotting.plot_bias_map(
        _bias(values), 3.0, '2 m temperature', 168
    )
    self.assertEqual(
        caption,
        '2 m temperature time-mean bias (forecast - ERA5), day 7 [K] vmin=-3,'
        ' vmax=3; data min=-5, max=2.',
    )

  def test_refuses_latitudes_running_north_to_south(self):
    bias = _bias(np.zeros((16, 4))).isel(latitude=slice(None, None, -1))
    with self.assertRaisesRegex(ValueError, 'south to north'):
      plotting.plot_bias_map(bias, 1.0, 'temperature', 24)


if __name__ == '__main__':
  absltest.main()
