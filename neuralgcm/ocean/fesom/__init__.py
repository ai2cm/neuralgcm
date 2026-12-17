"""fesom-jax's ocean in NeuralGCM, as `neuralgcm.ocean` describes it.

Importing fesom-jax turns on JAX's 64-bit mode for the whole process
(`fesom_jax.config`), which would make float64 the default dtype of every
model it joins. The package imports fesom-jax here, before any of its modules
can, and then puts the mode back as it was; `FesomStepper` sets the precision
of its own work. Where fesom-jax is not installed, as in upstream's
environment, the package's modules cannot be imported.
"""

import importlib.util

import jax

if importlib.util.find_spec('fesom_jax') is not None:
  _X64 = jax.config.jax_enable_x64
  import fesom_jax  # pylint: disable=g-import-not-at-top,unused-import

  jax.config.update('jax_enable_x64', _X64)
