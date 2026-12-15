"""Tests of the matmul default of dinosaur's Fourier transforms."""

from unittest import mock

from absl.testing import absltest
from dinosaur import spherical_harmonic
from neuralgcm.plus import fourier_matmul
import numpy as np


def _harmonics(**kwargs) -> spherical_harmonic.FastSphericalHarmonics:
  """Returns spherical harmonics of a TL31 grid."""
  grid = spherical_harmonic.Grid.TL31(
      spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics
  )
  return spherical_harmonic.FastSphericalHarmonics(
      longitude_wavenumbers=grid.longitude_wavenumbers,
      total_wavenumbers=grid.total_wavenumbers,
      longitude_nodes=grid.longitude_nodes,
      latitude_nodes=grid.latitude_nodes,
      latitude_spacing=grid.latitude_spacing,
      **kwargs,
  )


class UseMatmulFourierTransformsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # The patch is process-wide, so each test restores the original.
    restore = mock.patch.object(
        spherical_harmonic.FastSphericalHarmonics,
        '__post_init__',
        spherical_harmonic.FastSphericalHarmonics.__post_init__,
    )
    restore.start()
    self.addCleanup(restore.stop)

  def test_an_unset_fourier_method_becomes_matmul(self):
    fourier_matmul.use_matmul_fourier_transforms()
    # On a GPU, dinosaur would otherwise resolve an unset method to the FFT.
    with mock.patch('jax.default_backend', return_value='gpu'):
      self.assertEqual(_harmonics().resolved_fourier_method, 'matmul')

  def test_an_explicit_fourier_method_is_kept(self):
    fourier_matmul.use_matmul_fourier_transforms()
    harmonics = _harmonics(fourier_method='fft')
    self.assertEqual(harmonics.resolved_fourier_method, 'fft')

  def test_is_idempotent(self):
    fourier_matmul.use_matmul_fourier_transforms()
    patched = spherical_harmonic.FastSphericalHarmonics.__post_init__
    fourier_matmul.use_matmul_fourier_transforms()
    self.assertIs(
        spherical_harmonic.FastSphericalHarmonics.__post_init__, patched
    )

  def test_matmul_and_fft_transforms_agree(self):
    fourier_matmul.use_matmul_fourier_transforms()
    matmul, fft = _harmonics(), _harmonics(fourier_method='fft')
    self.assertEqual(matmul.resolved_fourier_method, 'matmul')
    x = (
        np.random.default_rng(0)
        .normal(size=(3, *matmul.nodal_shape))
        .astype(np.float32)
    )
    # The two differ only in how the Fourier sums over 64 longitudes are
    # ordered. Sums of 64 values of order 1 in float32, whose relative
    # precision is 1.2e-7, differ by at most about 64 * 1.2e-7 = 7.7e-6
    # between two orders of summation; 1e-4 leaves an order of magnitude of
    # margin.
    modal = matmul.transform(x)
    np.testing.assert_allclose(modal, fft.transform(x), atol=1e-4)
    np.testing.assert_allclose(
        matmul.inverse_transform(modal), fft.inverse_transform(modal), atol=1e-4
    )


if __name__ == '__main__':
  absltest.main()
