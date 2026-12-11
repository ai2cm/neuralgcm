"""Skips the FESOM ocean's tests where fesom-jax is not installed.

fesom-jax is a dependency of the fork's environment only. The legacy CI job runs
`pytest neuralgcm` in upstream's environment, without it. The rest of
`neuralgcm/ocean/` needs no fesom-jax and is tested there too.
"""

import importlib.util

if importlib.util.find_spec('fesom_jax') is None:
  collect_ignore_glob = ['*']
