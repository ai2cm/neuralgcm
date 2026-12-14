"""Checks that a frozen-core flux-head run left the frozen model bitwise unchanged.

  python ai2/scripts/atmosphere/check_frozen_core.py RUN_CHECKPOINTS STEP SOURCE_CHECKPOINTS SOURCE_STEP

RUN_CHECKPOINTS is the `checkpoints/` directory of a run trained with the
`frozen_core_checkpoint` override (`ngcm_tools.demo_config`), SOURCE_CHECKPOINTS
and SOURCE_STEP that override's value. Restores checkpoint STEP of the run, with
its parameters and with its EMA parameters, and SOURCE_STEP of the source with
its EMA parameters, and compares every persistent variable but the flux head's
(parameters, normalization statistics, orography, ...). Prints the number
compared and any that differ, and exits 1 if any differ or the flux head's
parameters are not finite.
"""

import argparse
import sys

from flax import nnx
import jax
from ngcm_tools import flux_diagnostics
import numpy as np
from terrax.training import checkpointing


def _flat(checkpoints_dir: str, step: int, use_ema_params: bool):
  model = checkpointing.model_from_training_checkpoint(
      checkpoints_dir, step=step, use_ema_params=use_ema_params
  )
  state = nnx.state(model, flux_diagnostics.PERSISTENT)
  return {
      '/'.join(map(str, path)): [
          np.asarray(getattr(leaf, 'data', leaf))
          for leaf in jax.tree.leaves(variable.get_value())
      ]
      for path, variable in nnx.to_flat_state(state)
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('run_checkpoints')
  parser.add_argument('step', type=int)
  parser.add_argument('source_checkpoints')
  parser.add_argument('source_step', type=int)
  args = parser.parse_args()

  source = _flat(args.source_checkpoints, args.source_step, True)
  failed = False
  for use_ema_params in (False, True):
    run = _flat(args.run_checkpoints, args.step, use_ema_params)
    head = {k for k in run if flux_diagnostics.FLUX_DATA_KEY in k}
    which = 'ema_params' if use_ema_params else 'params'
    if set(run) - head != set(source):
      print(f'{which}: the variables outside the flux head differ in name')
      failed = True
      continue
    differ = [
        name
        for name, values in source.items()
        if len(values) != len(run[name])
        or not all(map(np.array_equal, values, run[name]))
    ]
    nonfinite = [
        name
        for name in head
        if not all(
            np.all(np.isfinite(v)) for v in run[name] if v.dtype.kind == 'f'
        )
    ]
    print(
        f'{which}: {len(source)} variables outside the flux head compared,'
        f' {len(differ)} differ; {len(head)} flux-head variables,'
        f' {len(nonfinite)} not finite'
    )
    for name in differ + nonfinite:
      print(f'  {name}')
    failed |= bool(differ or nonfinite)
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
