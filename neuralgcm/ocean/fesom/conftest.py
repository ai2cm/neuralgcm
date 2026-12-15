"""Runs the FESOM ocean's tests in JAX's 64-bit mode, and only there.

Importing fesom-jax turns on JAX's 64-bit mode for the whole process
(`fesom_jax.config`), which would change the dtypes of every other test that
pytest runs in the same process. Here fesom-jax is imported once, in 64-bit
mode, as the stepper uses it; the mode is then put back as it was, and each
test of this directory runs with it on.

Where fesom-jax is not installed, as in the legacy CI job's environment
(upstream's, without the fork's dependencies), the directory is skipped.
"""

import importlib.util

if importlib.util.find_spec('fesom_jax') is None:
  collect_ignore_glob = ['*']
else:
  import jax
  import pytest

  _X64 = jax.config.jax_enable_x64
  # the stepper and everything of fesom-jax it imports, whose module-level
  # arrays are made as fesom-jax makes them, in 64-bit mode
  from neuralgcm.ocean.fesom import stepper  # pylint: disable=unused-import

  jax.config.update('jax_enable_x64', _X64)

  @pytest.fixture(autouse=True)
  def x64_mode():
    """Each test of the directory, in JAX's 64-bit mode."""
    with jax.enable_x64(True):
      yield
