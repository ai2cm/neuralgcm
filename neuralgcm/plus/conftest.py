"""Test setup shared by the tests of neuralgcm/plus."""

from neuralgcm.plus import fourier_matmul
import pytest


@pytest.fixture(autouse=True)
def _dinosaur_default_fourier_transforms():
  """Starts and ends every test with dinosaur's default Fourier transforms.

  Building a model makes matmul Fourier transforms the default for the whole
  process. A fixture, rather than a helper each test calls, is used because
  every test that builds a model, directly or through shared helpers, would
  otherwise leave the default changed for the tests after it.
  """
  fourier_matmul.use_dinosaur_default_fourier_transforms()
  yield
  fourier_matmul.use_dinosaur_default_fourier_transforms()
