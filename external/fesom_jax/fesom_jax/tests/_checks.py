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
from fesom_jax.tests._identity_gates import FWD_FRACTION_OF_PROBE, GRAD_FRACTION_OF_SIGNAL, on_cpu

# Two routes to the same change agree to this fraction of it: rounding is ~1e-13 of a change, a misplaced term O(1).
FRACTION_OF_CHANGE = GRAD_FRACTION_OF_SIGNAL

def assert_state_unchanged(ref, alt, what, *, probe):
    """``alt`` is the State ``ref``: every field bit for bit on CPU. On GPU, whose scatter-adds are unordered, each
    float field may move by at most ``FWD_FRACTION_OF_PROBE`` of what ``probe()``, a run with a negligible change,
    moves it."""
    probed = None if on_cpu() else probe()
    for field in dataclasses.fields(ref):
        x, y = getattr(alt, field.name), getattr(ref, field.name)
        if y is None:
            continue
        x, y = np.asarray(x), np.asarray(y)
        if probed is None or y.dtype.kind != "f":
            np.testing.assert_array_equal(x, y, err_msg=f"{what}: State.{field.name}")
            continue
        moved = float(np.abs(x - y).max())
        if moved > 0.0:
            response = float(np.abs(np.asarray(getattr(probed, field.name)) - y).max())
            assert moved <= FWD_FRACTION_OF_PROBE * response, (
                f"{what}: State.{field.name} moved {moved:.2e}, against {response:.2e} under the probe")


def assert_same_change(got, want, base, names, what):
    """``got`` and ``want``, two routes to the same change from ``base``, agree on each field in ``names`` to
    ``FRACTION_OF_CHANGE`` of that change, which must be nonzero."""
    for name in names:
        change = float(jnp.abs(getattr(want, name) - getattr(base, name)).max())
        gap = float(jnp.abs(getattr(got, name) - getattr(want, name)).max())
        assert change > 0.0, f"{what}: {name} did not change, so the comparison has no power"
        assert gap <= FRACTION_OF_CHANGE * change, f"{what}: {name} differs by {gap:.2e}; the change is {change:.2e}"


def assert_matches_central_differences(gradient, loss, x, h):
    """``gradient``, d loss/dx at ``x``, agrees with the central difference of step ``h/2`` to within the gap between it
    and the step-``h`` one: by Richardson, the step-``h/2`` difference's truncation error is a third of that gap. This
    holds only where truncation, set by the loss's third derivative, stands far above the rounding of the loss values;
    for a loss nearly linear in ``x`` the gap is rounding, which can cancel, so cube it (the cube's third derivative
    is known and large)."""
    f = {step: float(loss(jnp.asarray(x + step))) for step in (-h, -h / 2, h / 2, h)}
    coarse, fine = (f[h] - f[-h]) / (2 * h), (f[h / 2] - f[-h / 2]) / h
    gap = abs(coarse - fine)
    assert abs(gradient - fine) <= gap, f"gradient {gradient!r}, central difference {fine!r}, gap {gap:.2e}"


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
