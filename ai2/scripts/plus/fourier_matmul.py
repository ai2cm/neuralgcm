# Copied from ai2/ngcm_tools/ngcm_tools/fourier_matmul.py in PR #27
# (ai2-atmosphere-training), the baseline demo training, importing siblings
# in place of ngcm_tools. Import it from ngcm_tools once that merges.
"""Matmul Fourier transforms in dinosaur, so a batch split across GPUs stays split.

dinosaur's `FastSphericalHarmonics` does the longitude (Fourier) part of every
spherical harmonic transform either with an FFT or as a matmul against a DFT
basis. Left unset (`fourier_method=None`), it picks the FFT on GPU when the grid
isn't split across devices. XLA cannot partition an FFT along batch dimensions,
so when the batch is split across GPUs it gathers the whole batch onto every GPU
before each FFT and transforms all of it there. In the TL63 demo config that is
~16,000 all-gathers per training step.

The matmul partitions along the batch like any other dot. On RTX PRO 6000 GPUs,
2 starts x 2 members per GPU at the 24-hour stage, a training step takes 2.57 s
on 1 GPU with the matmul vs 2.70 s with the FFT, and 3.38 s on 2 GPUs with the
matmul vs 8.7 s with the FFT. The transform has no parameters, so checkpoints
are unaffected.

`use_matmul_fourier_transforms()` makes the matmul the default; an explicit
`fourier_method` is kept. Depends only on dinosaur.
"""

from dinosaur import spherical_harmonic

_post_init = spherical_harmonic.FastSphericalHarmonics.__post_init__


def _post_init_with_matmul_default(self) -> None:
  if self.fourier_method is None:
    object.__setattr__(self, 'fourier_method', 'matmul')
  _post_init(self)


def use_matmul_fourier_transforms() -> None:
  """Makes `FastSphericalHarmonics` use matmul Fourier transforms by default."""
  spherical_harmonic.FastSphericalHarmonics.__post_init__ = (
      _post_init_with_matmul_default
  )
