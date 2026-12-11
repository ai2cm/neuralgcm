"""The held tracer tendency (``step``'s ``ts_tendency``, ``step._ts_tendency_fields``, ``tracer_diff``'s ``tendency``) on
pi, on the forced path of a constant air state (no forcing files), PP mixing, no sea ice.

A top-layer temperature tendency equal to a surface heat flux spread over the top layer reproduces that flux handed
in through ``Params.surface_adj``: only if the seam adds ``dt·tendency·hnode_new`` where the surface flux enters (the
right-hand side of the implicit vertical diffusion). On pi's analytical path, where no surface flux depends on the
state, a uniform tendency changes the heat and salt content by exactly ``dt·rate·volume`` in one step. (Not over
more: the density it changed moves the flow, and the linear free surface's flux through the sea surface moves the
content.) A zero tendency leaves the state unchanged. The gradient with respect to the tendency's amplitude agrees
with central differences. In single precision the step has no implicit float32/float64 promotion and stays float32,
and the diffusion column's float64 arithmetic and rounding carry keep the tendency's content. The guards raise."""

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
from fesom_jax.surface_forcing import _static_from_mesh
from fesom_jax.tests._checks import (assert_matches_central_differences, assert_same_change, assert_single_state,
                                     assert_state_unchanged, implicit_promotions)
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
STEPS = 4
HEAT = 150.0               # W/m², into the ocean
RATE_T = 2e-6              # K/s, a uniform heating rate: 0.0144 K over STEPS
RATE_S = -3e-7             # 1/s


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
                             forcing_static=static, ts_tendency=tendency)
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
    """Q / (VCPW h_top) in the top layer, held over the steps, against Q through Params.surface_adj (which reaches
    the tracer only through bc_T under PP mixing)."""
    nodes = int(pi.mesh.nod2D)
    stock = _run(pi)
    flux = _run(pi, params=dataclasses.replace(Params.defaults(), surface_adj={"heat": jnp.full(nodes, HEAT)}))
    top = np.zeros(pi.wet.shape)
    top[:, 0] = HEAT / (VCPW * np.asarray(pi.s0.hnode)[:, 0])
    seam = _run(pi, {"T": jnp.asarray(top)})
    assert_same_change(seam, flux, stock, ("T", "S", "uv", "eta_n"), f"the seam against {HEAT} W/m²")


def test_a_uniform_tendency_changes_the_contents_by_rate_times_volume_in_a_step(pi):
    stock = _run(pi, forced=False, n_steps=1)
    tendency = {"T": jnp.asarray(np.where(pi.wet, RATE_T, 0.0)), "S": jnp.asarray(np.where(pi.wet, RATE_S, 0.0))}
    held = _run(pi, tendency, forced=False, n_steps=1)
    eps, levels = np.finfo(np.float64).eps, pi.wet.shape[1]
    for name, rate in (("T", RATE_T), ("S", RATE_S)):
        stock_field, held_field = np.asarray(getattr(stock, name)), np.asarray(getattr(held, name))
        added = float(np.sum(pi.volume * (held_field - stock_field)))
        # each value leaves a column solve rounded by up to ~levels·eps of the column's largest, so each difference
        # is off by up to that against rate·DT; the sum of the N differences rounds by up to ~N·eps of itself
        rtol = levels * eps * np.abs(stock_field).max() / abs(rate * DT) + pi.wet.sum() * eps
        np.testing.assert_allclose(added, rate * DT * pi.volume.sum(), rtol=rtol, err_msg=name)


def test_a_zero_tendency_leaves_the_state_unchanged(pi):
    zero, probe = (jnp.zeros(pi.wet.shape), 1e-8 * RATE_T * jnp.asarray(pi.wet))
    assert_state_unchanged(_run(pi), _run(pi, {"T": zero, "S": zero}), "a zero tendency",
                           probe=lambda: _run(pi, {"T": probe, "S": zero}))


def test_the_gradient_reaches_the_tendency_and_agrees_with_central_differences(pi):
    """d(mean cubed top-layer warming after the steps)/d(amplitude) of a smooth tendency field. Cubed: the warming is
    nearly linear in the amplitude, and its cube gives the central differences a truncation error far above the
    rounding (``assert_matches_central_differences``)."""
    lat = np.asarray(pi.mesh.geo_coord_nod2D)[:, 1]
    depth = np.exp(np.asarray(pi.mesh.Z)[None, :] / 200.0)                   # Z < 0: decays downward
    shape = np.where(pi.wet, np.cos(lat)[:, None] * np.concatenate([depth, depth[:, -1:]], axis=1), 0.0)
    area = np.asarray(pi.mesh.areasvol)[:, 0] * pi.wet[:, 0]

    stock = _run(pi, n_steps=2).T[:, 0]

    def loss(amplitude):
        state = _run(pi, {"T": amplitude * jnp.asarray(shape)}, n_steps=2)
        return jnp.sum(area * (state.T[:, 0] - stock) ** 3) / area.sum()

    gradient = float(jax.grad(loss)(jnp.asarray(1e-6)))
    assert gradient > 0.0, "a warming tendency must warm the surface"
    assert_matches_central_differences(gradient, loss, 1e-6, 2e-7)


# ---- single precision -------------------------------------------------------------------------------------------------
def _single_steps(pi, tendency, check_mixing=False):
    """Two single-precision steps with `tendency` (float32 fields); with `check_mixing`, the lines that mix float32
    and float64 operands implicitly instead of the state."""
    m32, fs, p = PR.cast_tree(pi.mesh), PR.cast_tree(pi.static), PR.cast_tree(Params.defaults())
    sf = PR.cast_tree(pi.sf)
    op = PR.cast_tree(ssh.build_ssh_operator(pi.mesh, dt=DT, precond_variant=1))
    st = jax.device_put(PR.cast_state(pi.s0))
    tendency = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), tendency)

    def go(st, tendency):
        for i in range(2):
            st = stepmod.step(st, m32, op, None, p, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                              forcing_static=fs, ts_tendency=tendency)
        return st

    if check_mixing:
        return implicit_promotions(lambda: jax.make_jaxpr(go)(st, tendency))
    with PR.scope("single"):
        return PR.jit(go, "single")(st, tendency)


def _uniform(pi):
    return {"T": np.where(pi.wet, RATE_T, 0.0), "S": np.where(pi.wet, RATE_S, 0.0)}


def test_single_precision_steps_have_no_implicit_promotion(pi):
    mixed = _single_steps(pi, _uniform(pi), check_mixing=True)
    assert not mixed, sorted(set(mixed))


def test_single_precision_steps_stay_float32_and_finite(pi):
    assert_single_state(_single_steps(pi, _uniform(pi)))


def test_in_single_precision_the_carry_keeps_the_tendencys_content(pi):
    """impl_vert_diff_one in single precision: the column in float64, T rounded to float32 once, the residual in the
    carry. Against the same column without the tendency, each column's content sum(T·h) + carry gains
    dt·sum(tendency·h) to float64 round-off (the diffusion moves content within the column only), while sum(T·h)
    alone misses it by the float32 rounding."""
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
    # float64 round-off of a column's content: up to ~nl·eps of the largest content, far below the float32 rounding
    # that the content would miss without the carry (checked next)
    assert error <= wet.shape[1] * np.finfo(np.float64).eps * np.abs(in_column(T0, c0)).max()
    rounded_only = in_column(Tn, 0.0) - in_column(T0, 0.0)
    assert np.abs(rounded_only - expected).max() > 10 * error


# ---- the guards -------------------------------------------------------------------------------------------------------
def test_guards():
    shape = (2, 3)
    field = jnp.arange(6.0).reshape(shape)
    with pytest.raises(NotImplementedError, match="dense"):
        stepmod._ts_tendency_fields({"T": field}, shape, halo_ctx=object())
    with pytest.raises(ValueError, match="shape"):
        stepmod._ts_tendency_fields({"T": field[:, :2]}, shape, halo_ctx=None)
    with pytest.raises(ValueError, match="unknown keys"):
        stepmod._ts_tendency_fields({"theta": field}, shape, halo_ctx=None)
    with pytest.raises(TypeError, match="dict"):
        stepmod._ts_tendency_fields(field, shape, halo_ctx=None)
    with pytest.raises(ValueError, match="is None"):
        stepmod._ts_tendency_fields({"T": None}, shape, halo_ctx=None)
    assert stepmod._ts_tendency_fields(None, shape, halo_ctx=None) == (None, None)
    T, S = stepmod._ts_tendency_fields({"S": field}, shape, halo_ctx=None)
    assert T is None and S is field


def test_a_tendency_below_the_sea_floor_does_nothing(pi):
    """The diffusion adds the tendency on the wet layers only, so what a caller puts below the sea floor is ignored."""
    T = np.where(pi.wet, np.asarray(pi.s0.T), 0.0)
    Kv = np.where(pi.wet, 1e-3, 0.0)
    hn = np.asarray(pi.s0.hnode)

    def diffused(tendency):
        return tracer_diff.impl_vert_diff_one(pi.mesh, jnp.asarray(T), jnp.asarray(Kv), jnp.asarray(hn), dt=DT,
                                              tendency=jnp.asarray(tendency))

    everywhere = np.full(pi.wet.shape, RATE_T)
    np.testing.assert_array_equal(np.asarray(diffused(everywhere)), np.asarray(diffused(np.where(pi.wet, RATE_T, 0.0))))
