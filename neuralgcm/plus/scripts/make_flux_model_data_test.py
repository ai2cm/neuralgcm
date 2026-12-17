import os

from absl.testing import absltest
from neuralgcm.plus.scripts import make_flux_model_data
import numpy as np
import pandas as pd
import xarray

_VARIABLES = make_flux_model_data.VARIABLES


def _store(path: str, times: int = 20, chunk: int = 4) -> xarray.Dataset:
  """Writes fluxes alternating between two values in time, returning them."""
  dims = ('time', 'longitude', 'latitude')
  coords = {
      'time': pd.date_range('2000-01-01', periods=times, freq='6h'),
      'longitude': np.arange(0.0, 360.0, 90.0),
      'latitude': np.array([-60.0, 0.0, 60.0]),
  }
  alternating = np.where(np.arange(times) % 2, 3.0, 1.0)[:, None, None]
  dataset = xarray.Dataset(
      {
          name: (dims, (i + alternating) * np.ones((times, 4, 3), np.float32))
          for i, name in enumerate(_VARIABLES)
      },
      coords=coords,
  )
  dataset.chunk({'time': chunk}).to_zarr(path)
  return xarray.open_zarr(path, chunks=None)


class SampleTimesTest(absltest.TestCase):

  def test_samples_whole_chunks_inside_the_window(self):
    dataset = _store(os.path.join(self.create_tempdir().full_path, 'f.zarr'))
    # Chunks start at times 0, 4, 8, 12 and 16; 2000-01-02T00 is time 4 and
    # 2000-01-04T12 is time 14, so only the chunks at 4 and 8 are inside.
    sample = make_flux_model_data.sample_times(
        dataset, '2000-01-02T00', '2000-01-04T12', chunks=2, seed=0
    )
    np.testing.assert_array_equal(sample.time.values, dataset.time.values[4:12])
    with self.assertRaisesRegex(ValueError, 'Only 2 chunks'):
      make_flux_model_data.sample_times(
          dataset, '2000-01-02T00', '2000-01-04T12', chunks=3, seed=0
      )


class StatisticsTest(absltest.TestCase):

  def test_mean_and_std_of_alternating_values(self):
    dataset = _store(os.path.join(self.create_tempdir().full_path, 'f.zarr'))
    means, stds = make_flux_model_data.statistics(dataset)
    for i, name in enumerate(_VARIABLES):
      # Half the times are i + 1 and half i + 3 everywhere, whatever the
      # weights of grid cells.
      self.assertAlmostEqual(means[name], i + 2.0, places=5)
      self.assertAlmostEqual(stds[name], 1.0, places=5)

  def test_weights_cells_by_cosine_of_latitude(self):
    dataset = _store(os.path.join(self.create_tempdir().full_path, 'f.zarr'))
    # 1 at the equator and 3 at 60S and 60N, whose cells weigh cos(60) = 0.5
    # each: the weighted mean is (1 + 0.5 * 3 * 2) / 2 = 2 and the weighted
    # variance (1 * 1 + 0.5 * 1 * 2) / 2 = 1, where unweighted they are 7/3
    # and 8/9.
    by_latitude = xarray.DataArray([3.0, 1.0, 3.0], dims='latitude')
    dataset = dataset.copy(
        data={k: (dataset[k] * 0 + by_latitude).values for k in _VARIABLES}
    )
    means, stds = make_flux_model_data.statistics(dataset)
    for name in _VARIABLES:
      self.assertAlmostEqual(means[name], 2.0, places=5)
      self.assertAlmostEqual(stds[name], 1.0, places=5)

  def test_scale_tables_and_write(self):
    means = {k: float(i) for i, k in enumerate(_VARIABLES)}
    stds = {k: 2.0 for k in _VARIABLES}
    tables = make_flux_model_data.scale_tables(means, stds, 'fluxes')
    self.assertCountEqual(
        tables, ['fluxes_means', 'fluxes_stds', 'fluxes_loss']
    )
    output_dir = self.create_tempdir().full_path
    make_flux_model_data.write(output_dir, tables)
    written = {
        name: xarray.open_dataset(os.path.join(output_dir, f'{name}.nc'))
        for name in tables
    }
    for name in _VARIABLES:
      self.assertEqual(float(written['fluxes_means'][name]), means[name])
      self.assertEqual(float(written['fluxes_stds'][name]), 2.0)
      self.assertEqual(float(written['fluxes_loss'][name]), 0.5)
    with self.assertRaisesRegex(FileExistsError, 'fluxes_means.nc exists'):
      make_flux_model_data.write(output_dir, tables)


if __name__ == '__main__':
  absltest.main()
