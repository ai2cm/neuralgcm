"""Tests of the matmul default of dinosaur's Fourier transforms.

`conftest.py` restores dinosaur's default before and after each test.
"""

from unittest import mock

from absl.testing import absltest
from dinosaur import spherical_harmonic
import jax
from neuralgcm.plus import fourier_matmul
from neuralgcm.plus import training_test_utils
import numpy as np

# Unit roundoff of float32.
_UNIT_ROUNDOFF = np.finfo(np.float32).eps / 2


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


def _assert_transforms_agree(actual, expected, terms: int):
  """Asserts two float32 transforms agree up to rounding.

  Args:
    actual: Values of one transform.
    expected: Values of the other.
    terms: Number of terms summed for each value, over both the Fourier and
      the Legendre parts of the transform.
  """
  # A float32 sum of n terms is within n * u * sum(|terms|) of the exact sum,
  # with u the unit roundoff. That worst case is not used as the tolerance:
  # for these random inputs sum(|terms|) exceeds the largest output by a
  # factor of order sqrt(n), but rounding errors of random sign typically grow
  # only as sqrt(n), not n. So the expected size of the difference between
  # the transforms is of order terms * u times the largest output, and the
  # tolerance allows a margin of 10 over that estimate. It is not a strict
  # bound.
  expected = np.asarray(expected)
  scale = np.abs(expected).max()
  atol = 10 * terms * _UNIT_ROUNDOFF * scale
  np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


class UseMatmulFourierTransformsTest(absltest.TestCase):

  def test_an_unset_fourier_method_becomes_matmul(self):
    fourier_matmul.use_matmul_fourier_transforms()
    # On a GPU, dinosaur would otherwise resolve an unset method to the FFT.
    with mock.patch.object(jax, 'default_backend', return_value='gpu'):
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

  def test_building_a_model_makes_matmul_the_default(self):
    training_test_utils.tiny_model()
    with mock.patch.object(jax, 'default_backend', return_value='gpu'):
      self.assertEqual(_harmonics().resolved_fourier_method, 'matmul')

  def test_matmul_and_fft_transforms_agree(self):
    fourier_matmul.use_matmul_fourier_transforms()
    matmul, fft = _harmonics(), _harmonics(fourier_method='fft')
    self.assertEqual(matmul.resolved_fourier_method, 'matmul')
    x = (
        np.random.default_rng(0)
        .normal(size=(3, *matmul.nodal_shape))
        .astype(np.float32)
    )
    # Each value sums over one axis of each of the two shapes: longitudes and
    # latitudes forward, wavenumbers m and total wavenumbers inverse.
    modal = matmul.transform(x)
    _assert_transforms_agree(
        modal, fft.transform(x), terms=sum(matmul.nodal_shape)
    )
    _assert_transforms_agree(
        matmul.inverse_transform(modal),
        fft.inverse_transform(modal),
        terms=sum(matmul.modal_shape),
    )


if __name__ == '__main__':
  absltest.main()
