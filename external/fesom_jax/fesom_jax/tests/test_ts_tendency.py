"""Tests for the held tracer tendencies, ``T`` and ``S`` of ``step``'s ``tendencies``, on pi with a constant
atmosphere (no forcing files).

The main checks: a top-layer temperature tendency must reproduce the surface heat flux it stands in for, and a
uniform tendency must change the heat and salt content by ``dt·rate·volume`` in one step. Single-precision steps
must stay float32."""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing as analytical
from fesom_jax import precision as PR
from fesom_jax import ssh
from fesom_jax import step as stepmod
from fesom_jax import tracer_diff
from fesom_jax.config import VCPW
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.step import HeldTendencies
from fesom_jax.surface_forcing import _static_from_mesh
from fesom_jax.tests._checks import (assert_matches_central_differences, assert_same_change, assert_single_state,
                                     assert_state_unchanged, implicit_promotions)
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
STEPS = 4
HEAT = 150.0               # W/m², into the ocean
RATE_T = 2e-6              # K/s, a uniform heating rate: 0.0144 K over STEPS
RATE_S = -3e-7             # psu/s


@pytest.fixture(scope="module")
def pi():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    static = _static_from_mesh(mesh, runoff_node=np.zeros(int(mesh.nod2D)), a_ice=np.zeros(int(mesh.nod2D)))
    wet = np.asarray(mesh.node_layer_mask)
    volume = np.where(wet, np.asarray(s0.hnode) * np.asarray(mesh.areasvol), 0.0)
    sf = constant_air(s0, tair=np.asarray(s0.T[:, 0]) - 1.5, shortwave=180.0, longwave=330.0, rain=3e-8)
    return SimpleNamespace(mesh=mesh, s0=s0, sf=sf, static=static, wet=wet, volume=volume,
                           op=ssh.build_ssh_operator(mesh, dt=DT), stress=analytical.surface_stress(mesh))


@functools.partial(jax.jit, static_argnames=("n_steps",))
def _advance(state, params, tendency, mesh, op, stress, sf, static, *, n_steps=STEPS):
    for i in range(n_steps):
        state = stepmod.step(state, mesh, op, stress, params, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                             forcing_static=static, tendencies=tendency)
    return state


def _run(pi, tendency=None, params=None, n_steps=STEPS, forced=True):
    """`n_steps` steps from the start: on the forced path of the constant air state, or (`forced` False) on pi's
    analytical path (its wind stress, no surface heat or salt flux)."""
    params = Params.defaults() if params is None else params
    if forced:
        return _advance(pi.s0, params, tendency, pi.mesh, pi.op, None, pi.sf, pi.static, n_steps=n_steps)
    return _advance(pi.s0, params, tendency, pi.mesh, pi.op, pi.stress, None, None, n_steps=n_steps)


def _content(pi, field):
    return float(np.sum(pi.volume * np.asarray(field)))


def test_a_top_layer_tendency_is_the_surface_heat_flux_it_spreads(pi):
    """A warming rate of Q / (VCPW·h_top) in the top layer must change the state as a surface heat flux Q does
    (passed through ``Params.surface_adj``; under PP mixing, that flux enters only at the surface)."""
    nodes = int(pi.mesh.nod2D)
    stock = _run(pi)
    flux = _run(pi, params=dataclasses.replace(Params.defaults(), surface_adj={"heat": jnp.full(nodes, HEAT)}))
    top = np.zeros(pi.wet.shape)
    top[:, 0] = HEAT / (VCPW * np.asarray(pi.s0.hnode)[:, 0])
    seam = _run(pi, HeldTendencies(T=jnp.asarray(top)))
    assert_same_change(seam, flux, stock, ("T", "S", "uv", "eta_n"), f"the seam against {HEAT} W/m²")


def test_a_uniform_tendency_changes_the_contents_by_rate_times_volume_in_a_step(pi):
    stock = _run(pi, forced=False, n_steps=1)
    tendency = HeldTendencies(T=jnp.asarray(np.where(pi.wet, RATE_T, 0.0)),
                              S=jnp.asarray(np.where(pi.wet, RATE_S, 0.0)))
    held = _run(pi, tendency, forced=False, n_steps=1)
    eps, levels = np.finfo(np.float64).eps, pi.wet.shape[1]
    for name, rate in (("T", RATE_T), ("S", RATE_S)):
        stock_field, held_field = np.asarray(getattr(stock, name)), np.asarray(getattr(held, name))
        added = float(np.sum(pi.volume * (held_field - stock_field)))
        # tolerance: each column solve rounds by up to ~levels·eps of the column's largest value, and summing the
        # N differences adds up to ~N·eps
        rtol = levels * eps * np.abs(stock_field).max() / abs(rate * DT) + pi.wet.sum() * eps
        np.testing.assert_allclose(added, rate * DT * pi.volume.sum(), rtol=rtol, err_msg=name)


def test_a_zero_tendency_leaves_the_state_unchanged(pi):
    zero, probe = (jnp.zeros(pi.wet.shape), 1e-8 * RATE_T * jnp.asarray(pi.wet))
    assert_state_unchanged(_run(pi), _run(pi, HeldTendencies(T=zero, S=zero)), "a zero tendency",
                           probe=lambda: _run(pi, HeldTendencies(T=probe, S=zero)))


def test_the_gradient_reaches_the_tendency_and_agrees_with_central_differences(pi):
    """The gradient of the mean cubed top-layer warming with respect to a tendency's amplitude must match central
    differences. Cubed because the warming is nearly linear in the amplitude, which would leave the central
    differences nothing to check (``assert_matches_central_differences``)."""
    lat = np.asarray(pi.mesh.geo_coord_nod2D)[:, 1]
    depth = np.exp(np.asarray(pi.mesh.Z)[None, :] / 200.0)                   # Z < 0: decays downward
    shape = np.where(pi.wet, np.cos(lat)[:, None] * np.concatenate([depth, depth[:, -1:]], axis=1), 0.0)
    area = np.asarray(pi.mesh.areasvol)[:, 0] * pi.wet[:, 0]

    stock = _run(pi, n_steps=2).T[:, 0]

    def loss(amplitude):
        state = _run(pi, HeldTendencies(T=amplitude * jnp.asarray(shape)), n_steps=2)
        return jnp.sum(area * (state.T[:, 0] - stock) ** 3) / area.sum()

    gradient = float(jax.grad(loss)(jnp.asarray(1e-6)))
    assert gradient > 0.0, "a warming tendency must warm the surface"
    assert_matches_central_differences(gradient, loss, 1e-6, 2e-7)


# ---- single precision -------------------------------------------------------------------------------------------------
def _single_steps(pi, tendency, check_mixing=False):
    """Two single-precision steps with `tendency`. Returns the state, or with `check_mixing` the code lines that mix
    float32 and float64 implicitly."""
    m32, fs, p = PR.cast_tree(pi.mesh), PR.cast_tree(pi.static), PR.cast_tree(Params.defaults())
    sf = PR.cast_tree(pi.sf)
    op = PR.cast_tree(ssh.build_ssh_operator(pi.mesh, dt=DT, precond_variant=1))
    st = jax.device_put(PR.cast_state(pi.s0))
    tendency = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), tendency)

    def go(st, tendency):
        for i in range(2):
            st = stepmod.step(st, m32, op, None, p, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                              forcing_static=fs, tendencies=tendency)
        return st

    if check_mixing:
        return implicit_promotions(lambda: jax.make_jaxpr(go)(st, tendency))
    with PR.scope("single"):
        return PR.jit(go, "single")(st, tendency)


def _uniform(pi):
    return HeldTendencies(T=np.where(pi.wet, RATE_T, 0.0), S=np.where(pi.wet, RATE_S, 0.0))


def test_single_precision_steps_have_no_implicit_promotion(pi):
    mixed = _single_steps(pi, _uniform(pi), check_mixing=True)
    assert not mixed, sorted(set(mixed))


def test_single_precision_steps_stay_float32_and_finite(pi):
    assert_single_state(_single_steps(pi, _uniform(pi)))


def test_in_single_precision_a_tendency_changes_the_mean_as_in_double_precision(pi):
    """Over two steps, a uniform tendency must change the volume-mean temperature and salinity in single precision as
    it does in double precision, to float32 rounding."""
    single, single_stock = _single_steps(pi, _uniform(pi)), _single_steps(pi, None)
    double, double_stock = _run(pi, _uniform(pi), n_steps=2), _run(pi, n_steps=2)

    def mean_change(held, stock, name):
        change = np.asarray(getattr(held, name), np.float64) - np.asarray(getattr(stock, name), np.float64)
        return float(np.sum(pi.volume * change) / pi.volume.sum())

    for name in ("T", "S"):
        expected = mean_change(double, double_stock, name)
        # each of the two single-precision runs rounds every value by up to half of eps·|value| in each of two steps
        rounding = 2 * np.finfo(np.float32).eps * float(np.abs(np.asarray(getattr(double, name))).max())
        assert abs(expected) > 10 * rounding, f"{name}: the tendency's change is too small to tell from rounding"
        assert abs(mean_change(single, single_stock, name) - expected) <= rounding, name


def test_in_single_precision_the_carry_keeps_the_tendencys_content(pi):
    """In single precision, the diffusion solves each column in float64, rounds T to float32 once and keeps the
    rounding error in a carry. Counting the carry, each column's content must gain exactly dt·sum(tendency·h), to
    float64 rounding; without the carry, it would miss by the float32 rounding."""
    mesh, wet = pi.mesh, pi.wet
    T = np.where(wet, np.asarray(pi.s0.T), 0.0).astype(np.float32)
    Kv = np.where(wet, 1e-3, 0.0).astype(np.float32)
    hn = np.asarray(pi.s0.hnode, np.float64)
    tendency = np.where(wet, 1e-7 * np.cos(np.arange(wet.shape[0]))[:, None], 0.0).astype(np.float32)
    mesh32 = PR.cast_tree(mesh)
    hn_d = jnp.asarray(hn, jnp.float64)                     # placed outside the scope (stays float64)

    def diffused(tendency):
        with PR.scope("single"):
            return tracer_diff.impl_vert_diff_one(mesh32, jnp.asarray(T), jnp.asarray(Kv), hn_d, dt=DT,
                                                  carry=jnp.zeros(T.shape, jnp.float32),
                                                  tendency=jnp.asarray(tendency))

    (Tn, cn), (T0, c0) = diffused(tendency), diffused(np.zeros_like(tendency))
    assert Tn.dtype == jnp.float32
    in_column = lambda X, c: np.where(wet, np.asarray(X, np.float64) * hn + np.asarray(c, np.float64), 0.0).sum(1)  # noqa: E731
    expected = DT * np.where(wet, tendency.astype(np.float64) * hn, 0.0).sum(axis=1)
    error = np.abs(in_column(Tn, cn) - in_column(T0, c0) - expected).max()
    # float64 rounding of a column's content: ~nl·eps of the largest content, far below the float32 rounding checked
    # next
    assert error <= wet.shape[1] * np.finfo(np.float64).eps * np.abs(in_column(T0, c0)).max()
    rounded_only = in_column(Tn, 0.0) - in_column(T0, 0.0)
    assert np.abs(rounded_only - expected).max() > 10 * error


# ---- the guards -------------------------------------------------------------------------------------------------------
def test_guards():
    field = jnp.arange(6.0).reshape((2, 3))
    state = SimpleNamespace(T=field, S=field)
    check = functools.partial(stepmod._checked_tendencies, st=state, ice_cfg=None, step_forcing=None)
    salt_only = HeldTendencies(S=field)
    assert check(salt_only, halo_ctx=None) is salt_only
    with pytest.raises(NotImplementedError, match="dense"):
        check(salt_only, halo_ctx=object())
    for name in ("T", "S"):
        with pytest.raises(ValueError, match=f"tendencies.{name} has shape"):
            check(HeldTendencies(**{name: field[:, :2]}), halo_ctx=None)


def test_a_tendency_below_the_sea_floor_does_nothing(pi):
    """Values a caller puts below the sea floor are ignored: the tendency is added on wet layers only."""
    T = np.where(pi.wet, np.asarray(pi.s0.T), 0.0)
    Kv = np.where(pi.wet, 1e-3, 0.0)
    hn = np.asarray(pi.s0.hnode)

    def diffused(tendency):
        return tracer_diff.impl_vert_diff_one(pi.mesh, jnp.asarray(T), jnp.asarray(Kv), jnp.asarray(hn), dt=DT,
                                              tendency=jnp.asarray(tendency))

    everywhere = np.full(pi.wet.shape, RATE_T)
    np.testing.assert_array_equal(np.asarray(diffused(everywhere)), np.asarray(diffused(np.where(pi.wet, RATE_T, 0.0))))
