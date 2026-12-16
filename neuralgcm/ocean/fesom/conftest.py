"""Skips the FESOM ocean's tests where fesom-jax is not installed.

That is the legacy CI job's environment (upstream's, without the fork's
dependencies).
"""

import importlib.util

if importlib.util.find_spec('fesom_jax') is None:
  collect_ignore_glob = ['*']
