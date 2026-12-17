"""Importing the package leaves JAX's 64-bit mode as it was.

fesom-jax turns the mode on for the whole process when imported, which would
make float64 the default dtype of every model the stepper joins, and of every
other test in the same pytest worker.
"""

import os
import subprocess
import sys

from absl.testing import absltest
from absl.testing import parameterized


class ImportTest(parameterized.TestCase):

  @parameterized.named_parameters(('off', False), ('on', True))
  def test_importing_the_stepper_leaves_jaxs_64_bit_mode_as_it_was(self, x64):
    # in a process of its own, since this one has imported fesom-jax already
    shown = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import jax; import neuralgcm.ocean.fesom.stepper;'
                ' print(jax.config.jax_enable_x64)'
            ),
        ],
        env=os.environ | {'JAX_ENABLE_X64': str(int(x64))},
        capture_output=True,
        text=True,
        check=True,
    )
    self.assertEqual(shown.stdout.split()[-1], str(x64))


if __name__ == '__main__':
  absltest.main()
