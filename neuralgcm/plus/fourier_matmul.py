"""Matmul Fourier transforms in dinosaur, so a batch split across GPUs stays split.

dinosaur's `FastSphericalHarmonics` does the longitude (Fourier) part of every
spherical harmonic transform either with an FFT or as a matrix product with a
DFT basis. Left unset (`fourier_method=None`), it picks the FFT on GPU when it
is given no mesh, and plus never gives it one: plus's grids set no
`partition_schema_key`, so they use FFTs on GPU even with longitude or latitude
sharded. XLA cannot partition an FFT along batch dimensions, so when the batch
or ensemble is split across GPUs it gathers the whole array onto every GPU
before each FFT and transforms all of it there.

The matrix product partitions along the batch like any other dot. Measured with
the baseline demo training (TL63 demo config, RTX PRO 6000 GPUs, 2 starts x 2
members per GPU at the 24-hour stage), a training step takes 2.57 s on 1 GPU
with the matmul vs 2.70 s with the FFT, and 3.38 s on 2 GPUs with the matmul vs
8.7 s with the FFT. The transform has no parameters, so checkpoints are
unaffected.

terrax builds the dinosaur grids and offers no way to set `fourier_method`, so
`use_matmul_fourier_transforms` patches dinosaur instead. Remove this module
once terrax has a `fourier_method` option (neuralgcm/terrax#213).

The patch reaches only `FastSphericalHarmonics` constructed after it. terrax's
`YlmMapper.dinosaur_grid` is an lru_cache that lasts as long as the process and
is keyed by value, so a dinosaur grid that a `YlmMapper` traced before
`ModelConfig.build` would keep the FFT, also for equal `YlmMapper`s built
later. No code path does that today.
"""

from dinosaur import spherical_harmonic

_post_init = spherical_harmonic.FastSphericalHarmonics.__post_init__


def _post_init_with_matmul_default(
    self: spherical_harmonic.FastSphericalHarmonics,
) -> None:
  if self.fourier_method is None:
    # The dataclass is frozen.
    object.__setattr__(self, 'fourier_method', 'matmul')
  _post_init(self)


def use_matmul_fourier_transforms() -> None:
  """Makes `FastSphericalHarmonics` use matmul Fourier transforms by default.

  An explicit `fourier_method` is kept. The patch is process-wide: it applies
  to every `FastSphericalHarmonics` constructed afterwards, including dinosaur
  grids that have nothing to do with training, but not to ones constructed
  before. Calling it again has no further effect.
  """
  spherical_harmonic.FastSphericalHarmonics.__post_init__ = (
      _post_init_with_matmul_default
  )


def use_dinosaur_default_fourier_transforms() -> None:
  """Undoes `use_matmul_fourier_transforms`, for tests.

  `FastSphericalHarmonics` constructed while the patch was on keep the method
  it gave them.
  """
  spherical_harmonic.FastSphericalHarmonics.__post_init__ = _post_init
