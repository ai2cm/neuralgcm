import posixpath

from absl.testing import absltest
import dacite
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus.scripts import make_demo_model_data
import numpy as np
import pandas as pd
import xarray


def _surface() -> xarray.Dataset:
  """Static surface fields, as `ModelData.surface` selects them."""
  grid = demo_test_utils.grids().model.lon_lat_grid
  surface = test_utils.orography_dataset(grid).rename(
      orography='geopotential_at_surface'
  )
  surface['land_sea_mask'] = test_utils.land_sea_mask(grid)
  return surface


def _era5_store(surface: xarray.Dataset) -> xarray.Dataset:
  """`surface` repeated at 3 times, with a field that changes with time."""
  times = pd.date_range('2020-01-01', periods=3, freq='6h')
  store = surface.expand_dims(time=times)
  temperature = np.arange(3.0)[:, None, None] * xarray.ones_like(
      store['land_sea_mask']
  )
  return store.assign(temperature=temperature)


class StaticSurfaceTest(absltest.TestCase):

  def test_selects_static_fields(self):
    surface = _surface()
    xarray.testing.assert_identical(
        make_demo_model_data.static_surface(_era5_store(surface)), surface
    )

  def test_without_time(self):
    surface = _surface()
    xarray.testing.assert_identical(
        make_demo_model_data.static_surface(surface), surface
    )

  def test_raises_if_field_changes(self):
    store = _era5_store(_surface())
    store['land_sea_mask'] = store['land_sea_mask'] + store['temperature']
    with self.assertRaisesRegex(ValueError, 'land_sea_mask'):
      make_demo_model_data.static_surface(store)


class WriteTest(absltest.TestCase):

  def test_demo_config_reads_written_files(self):
    config = demo_test_utils.demo_training()['model_data']
    remote_dir = posixpath.dirname(config['surface_path'])
    local_dir = 'memory://make_demo_model_data_test'

    def local(path):
      self.assertEqual(posixpath.dirname(path), remote_dir)
      return posixpath.join(local_dir, posixpath.basename(path))

    config = dacite.from_dict(
        model_data_lib.ModelDataConfig,
        {
            'surface_path': local(config['surface_path']),
            'scales': {k: local(v) for k, v in config['scales'].items()},
        },
    )
    surface = _surface()
    scales = make_demo_model_data.scale_tables()
    make_demo_model_data.write(local_dir, surface, scales)
    loaded = config.load()
    xarray.testing.assert_identical(loaded.surface, surface)
    self.assertEqual(set(loaded.scales), set(scales))
    for name, table in scales.items():
      xarray.testing.assert_identical(loaded.scales[name], table)


if __name__ == '__main__':
  absltest.main()
