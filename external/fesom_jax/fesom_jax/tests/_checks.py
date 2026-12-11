"""Shared assertions for tests that compare model states, gradients and single-precision steps.

Each bound is a scale measured in the test or derived from the arithmetic, as in ``_identity_gates``, not a tolerance
tuned to today's numbers.
"""

from __future__ import annotations

import dataclasses
import traceback

import jax.numpy as jnp
import numpy as np
from jax._src import dtypes as D

from fesom_jax import precision as PR


def implicit_promotions(trace):
    """The fesom_jax lines at which ``trace()`` mixes float32 and float64 operands implicitly, traced in single
    precision. ``trace`` traces the code, e.g. ``lambda: jax.make_jaxpr(go)(state)``."""
    mixed, original, floats = [], D.lattice_result_type, {np.dtype("float32"), np.dtype("float64")}

    def check(*args):
        kinds = set()
        for a in args:
            dtype = getattr(a, "dtype", None)
            weak = getattr(a, "weak_type", False) or getattr(getattr(a, "aval", None), "weak_type", False)
            if dtype is not None and not weak and np.dtype(dtype) in floats:
                kinds.add(np.dtype(dtype))
        if len(kinds) == 2:
            frames = [frame for frame in traceback.extract_stack() if "/fesom_jax/" in frame.filename
                      and "/tests/" not in frame.filename and "precision.py" not in frame.filename]
            mixed.append(f"{frames[-1].filename.split('/')[-1]}:{frames[-1].lineno}" if frames else "?")
        return original(*args)

    D.lattice_result_type = check
    try:
        with PR.scope("single"):
            trace()
    finally:
        D.lattice_result_type = original
    return mixed


def assert_single_state(state):
    """Every State field float32 but the WP_full ones (float64), and finite."""
    for field in dataclasses.fields(state):
        a = getattr(state, field.name)
        if a is None:                             # the ICE_AVG_FIELDS of an ice_ave_steps 1 State
            continue
        want = jnp.float64 if field.name in PR.STATE_F64 else jnp.float32
        assert a.dtype == want, field.name
        assert bool(jnp.all(jnp.isfinite(a))), field.name
