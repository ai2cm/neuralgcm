"""Maps drawn as ai2cm/ace draws its inference maps (`fme/ace/aggregator/plotting.py`): pixel-exact images.

`plot_imshow` draws a (latitude, longitude) array as an image whose size in pixels is the array's: no axes, no
ticks, north up, longitude rolled by `ROLL_LON_PIXELS` as ACE rolls it, and ACE's inline colorbar (a NaN column,
then a ramp from vmin at the bottom to vmax at the top) on the right. Two differences from ACE, for scoring:
`plot_bias_map` takes fixed color limits rather than the data's, so maps compare across runs, and puts both the limits
and the data's range in its caption so saturation shows; and it upscales TL63's 128x64 grid by an integer factor
(nearest neighbour), so the pixels stay crisp where wandb enlarges the image.
"""

import io

from matplotlib import figure as mpl_figure
import numpy as np
from PIL import Image
import xarray

# the longitude roll ACE applies, in grid points
ROLL_LON_PIXELS = 5
# the nearest-neighbour upscaling of each grid point: TL63's 128x64 becomes 512x256
UPSCALE = 4
_DPI = 100


def _roll_lon_by_n_pixels(
    data: np.ndarray, pixels: int = ROLL_LON_PIXELS
) -> np.ndarray:
  return np.roll(data, pixels, axis=-1)


def _upscale(data: np.ndarray, factor: int) -> np.ndarray:
  """`data` (latitude, longitude), each point repeated `factor` times along both."""
  if factor < 1:
    raise ValueError(
        f'the upscaling factor must be a positive integer, got {factor}'
    )
  return np.repeat(np.repeat(data, factor, axis=0), factor, axis=1)


def plot_imshow(
    data: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str = 'RdBu_r',
    use_colorbar: bool = True,
) -> mpl_figure.Figure:
  """`data` (latitude south to north, longitude), drawn north up in a figure of exactly its size in pixels.

  As ACE's `plot_imshow`, without its rolling: the colorbar, if used, is a NaN column then a vmin-to-vmax ramp, each
  2.5% of the width (at least 1 pixel).
  """
  data = np.flip(data, axis=-2)
  if use_colorbar:
    height, width = data.shape
    colorbar_width = max(1, int(0.025 * width))
    ramp = np.repeat(
        np.linspace(vmin, vmax, height)[:, np.newaxis], colorbar_width, axis=1
    )
    ramp = np.flipud(ramp)  # images start at the top
    padding = np.full((height, colorbar_width), np.nan)
    data = np.concatenate((data, padding, ramp), axis=1)
  figure = mpl_figure.Figure(figsize=np.array(data.T.shape) / _DPI, dpi=_DPI)
  axes = figure.add_axes((0, 0, 1, 1))
  axes.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
  axes.set_axis_off()
  return figure


def to_png(figure: mpl_figure.Figure) -> Image.Image:
  """`figure`, rendered at its own size in pixels."""
  buffer = io.BytesIO()
  figure.savefig(buffer, format='png', dpi=_DPI)
  buffer.seek(0)
  return Image.open(buffer)


def plot_bias_map(
    bias: xarray.DataArray,
    limit: float,
    long_name: str,
    lead_hours: int,
    upscale: int = UPSCALE,
) -> tuple[mpl_figure.Figure, str]:
  """A map of `bias` (longitude, latitude) on the fixed scale [-limit, limit] in RdBu_r, and its caption.

  Returns:
    The figure, and a caption as ACE's: what is mapped, its units, the color limits and the data's range.
  """
  if not limit > 0:
    raise ValueError(f'the color limit must be positive, got {limit}')
  values = bias.transpose('latitude', 'longitude').values
  if not np.all(np.diff(bias.latitude.values) > 0):
    raise ValueError('expected latitudes running south to north')
  data = _upscale(_roll_lon_by_n_pixels(values), upscale)
  figure = plot_imshow(data, vmin=-limit, vmax=limit)
  units = bias.attrs.get('units', 'unknown units')
  caption = (
      f'{long_name} time-mean bias (forecast - ERA5), day'
      f' {lead_hours / 24:g} [{units}] vmin={-limit:.4g}, vmax={limit:.4g};'
      f' data min={np.nanmin(values):.4g}, max={np.nanmax(values):.4g}.'
  )
  return figure, caption
