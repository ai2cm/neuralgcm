"""Skips the ocean's tests where fesom-jax is not installed.

The ocean needs fesom-jax, a dependency of the fork's environment only. The
legacy CI job runs `pytest neuralgcm` in upstream's environment, without it.
"""

import importlib.util

if importlib.util.find_spec('fesom_jax') is None:
  collect_ignore_glob = ['*']
