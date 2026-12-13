# Copied from ai2/ngcm_tools/ngcm_tools/fourier_matmul_test.py in PR #27
# (ai2-atmosphere-training), the baseline demo training, importing siblings
# in place of ngcm_tools. Import it from ngcm_tools once that merges.
"""Tests of the matmul Fourier default for dinosaur's spherical harmonics."""

from dinosaur import spherical_harmonic
import fourier_matmul
import numpy as np
import pytest


@pytest.fixture
def matmul_default(monkeypatch):
  # restored after the test
  monkeypatch.setattr(
      spherical_harmonic.FastSphericalHarmonics,
      '__post_init__',
      spherical_harmonic.FastSphericalHarmonics.__post_init__,
  )
  fourier_matmul.use_matmul_fourier_transforms()


def _harmonics(**kwargs) -> spherical_harmonic.FastSphericalHarmonics:
  grid = spherical_harmonic.Grid.with_wavenumbers(
      longitude_wavenumbers=22,
      spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics,
  )
  return spherical_harmonic.FastSphericalHarmonics(
      longitude_wavenumbers=grid.longitude_wavenumbers,
      total_wavenumbers=grid.total_wavenumbers,
      longitude_nodes=grid.longitude_nodes,
      latitude_nodes=grid.latitude_nodes,
      latitude_spacing=grid.latitude_spacing,
      **kwargs,
  )


def test_an_unset_fourier_method_becomes_matmul(matmul_default):
  assert _harmonics().resolved_fourier_method == 'matmul'


def test_an_explicit_fourier_method_is_kept(matmul_default):
  assert _harmonics(fourier_method='fft').resolved_fourier_method == 'fft'


def test_matmul_and_fft_transforms_agree(matmul_default):
  matmul, fft = _harmonics(), _harmonics(fourier_method='fft')
  x = (
      np.random.default_rng(0)
      .normal(size=(3, *matmul.nodal_shape))
      .astype(np.float32)
  )
  np.testing.assert_allclose(matmul.transform(x), fft.transform(x), atol=1e-5)
  modal = matmul.transform(x)
  np.testing.assert_allclose(
      matmul.inverse_transform(modal), fft.inverse_transform(modal), atol=1e-5
  )
