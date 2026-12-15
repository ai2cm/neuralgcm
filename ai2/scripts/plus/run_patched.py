"""Runs a plus training module with the runtime patches of the baseline demo training.

  python ai2/scripts/plus/run_patched.py MODULE [ARGS...]

e.g. `neuralgcm.plus.train` or `neuralgcm.plus.reference_train`. Before running
MODULE as `python -m MODULE ARGS...` would, applies the ngcm_tools patches that
ai2/scripts/atmosphere/train_demo_config.py (PR #27) applies:

- `fourier_matmul.use_matmul_fourier_transforms()`: dinosaur's Fourier
  transforms as matmuls, since XLA gathers the whole batch onto every GPU around
  each FFT when the batch is split across GPUs.
- `terrax_patches.use_batch_outer_vmap()`: terrax's `RolloutTrainer` (used by
  `reference_train`) vectorizes with the batch outermost, so it stays split.
"""

import runpy
import sys

from ngcm_tools import fourier_matmul
from ngcm_tools import terrax_patches


def main() -> None:
  if len(sys.argv) < 2:
    sys.exit(__doc__)
  module = sys.argv[1]
  fourier_matmul.use_matmul_fourier_transforms()
  terrax_patches.use_batch_outer_vmap()
  sys.argv = [module, *sys.argv[2:]]
  runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
  main()
