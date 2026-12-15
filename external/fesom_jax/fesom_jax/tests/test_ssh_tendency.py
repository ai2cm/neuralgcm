"""Tests for the held sea-surface-height tendency, ``eta_n`` of ``step``'s ``tendencies``, on pi from rest.

The main checks, under linfs, zstar and the split-explicit free surface: the ocean's volume must grow by
``dt·sum(area·tendency)`` a step; under zstar the layer thicknesses must follow the new surface; and a uniform
temperature and salinity must stay uniform, which holds only if the added water carries the surface values.
Single-precision steps must stay float32."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing as analytical
from fesom_jax import precision as PR
from fesom_jax import ssh, ssh_se
from fesom_jax import step as stepmod
from fesom_jax.ale import AleConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.ssh_se import SeConfig
from fesom_jax.state import State
from fesom_jax.step import HeldTendencies
from fesom_jax.surface_forcing import _static_from_mesh
from fesom_jax.tests._checks import (FRACTION_OF_CHANGE, assert_matches_central_differences, assert_single_state,
                                     assert_state_unchanged, implicit_promotions)
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
STEPS = 3
RATE = 1e-6                # m/s: up to 2.3 mm of sea surface height a step
T0, S0 = 10.0, 35.0        # the rest state's uniform temperature [°C] and salinity [psu]
FREE_SURFACES = {"linfs": None, "zstar": AleConfig(), "split_explicit": AleConfig(split_explicit=SeConfig(M=20))}
ZSTAR = ("zstar", "split_explicit")
EPS = np.finfo(np.float64).eps


@functools.partial(jax.jit, static_argnames=("ale_cfg", "n_steps"))
def _advance(state, tendencies, mesh, op, stress, *, ale_cfg, n_steps):
    for i in range(n_steps):
        state = stepmod.step(state, mesh, op, stress, Params.defaults(), dt=DT, is_first_step=(i == 0),
                             ale_cfg=ale_cfg, tendencies=tendencies)
    return state


@pytest.fixture(scope="module")
def pi():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = ssh_se.with_tables(load_mesh())
    lat = np.asarray(mesh.geo_coord_nod2D)[:, 1]
    rest = {name: State.rest(mesh, T0, S0, ale_cfg=ale) for name, ale in FREE_SURFACES.items()}
    rest["split_explicit"] = ssh_se.cold_start(rest["split_explicit"], mesh)
    pi = SimpleNamespace(mesh=mesh, rest=rest, op=ssh.build_ssh_operator(mesh, dt=DT),
                         stress=analytical.surface_stress(mesh), wet=np.asarray(mesh.node_layer_mask),
                         area=np.asarray(mesh.areasvol)[:, 0],
                         rate=RATE * (0.3 + np.cos(2.0 * lat)))       # both signs, and a mean that is not zero
    pi.stock = {name: _run(pi, name, None) for name in FREE_SURFACES}
    pi.held = {name: _run(pi, name, pi.rate) for name in FREE_SURFACES}
    return pi


def _run(pi, name, rate, n_steps=STEPS):
    """`n_steps` steps from rest under the free surface `name`, with the sea-surface-height tendency `rate` (or
    without one), forced by pi's analytical wind."""
    tendencies = None if rate is None else HeldTendencies(eta_n=jnp.asarray(rate))
    return _advance(pi.rest[name], tendencies, pi.mesh, pi.op, pi.stress, ale_cfg=FREE_SURFACES[name],
                    n_steps=n_steps)


@pytest.mark.parametrize("name", FREE_SURFACES)
def test_the_volume_grows_by_the_tendency(pi, name):
    """The transport only moves water between nodes, so the tendency is all that changes the volume."""
    added = float(np.sum(pi.area * (np.asarray(pi.held[name].hbar) - np.asarray(pi.stock[name].hbar))))
    expected = STEPS * DT * float(np.sum(pi.area * pi.rate))
    moved = STEPS * DT * float(np.sum(pi.area * np.abs(pi.rate)))       # the volume added and removed, the scale
    assert expected > 0.1 * moved, "the tendency's area mean is nearly zero; the test has no power"
    assert abs(added - expected) <= FRACTION_OF_CHANGE * moved
    np.testing.assert_array_equal(np.asarray(pi.held[name].eta_n), np.asarray(pi.held[name].hbar))


@pytest.mark.parametrize("name", ZSTAR)
def test_under_zstar_the_layers_follow_the_new_surface(pi, name):
    """Each column must be thicker than at rest by its sea surface height, and no water may cross the surface, where
    a tendency left out of the thickness update would leave a vertical velocity of its own size."""
    held, rest = pi.held[name], pi.rest[name]
    column = lambda state: np.where(pi.wet, np.asarray(state.hnode), 0.0).sum(axis=1)       # noqa: E731
    change = np.abs(np.asarray(held.hbar) - np.asarray(pi.stock[name].hbar)).max()
    assert change > 0.5 * STEPS * DT * RATE, "the tendency barely moved the surface; the test has no power"
    # each step rounds each layer's thickness, and each column sum rounds once a layer: both relative to the depth
    rounding = (STEPS + pi.wet.shape[1]) * EPS * column(rest).max()
    assert np.abs(column(held) - column(rest) - np.asarray(held.hbar)).max() <= rounding
    assert np.abs(np.asarray(held.w)[:, 0]).max() <= FRACTION_OF_CHANGE * np.abs(pi.rate).max()


@pytest.mark.parametrize("name", FREE_SURFACES)
def test_a_uniform_temperature_and_salinity_stay_uniform(pi, name):
    """Over a step from a uniform tracer X, the advection leaves the top layer at X·(1 − x), with x = dt·tendency /
    its new thickness, since the layer's volume changed by more than its fluxes brought. The added water's X·x then
    gives X·(1 − x²), and the vertical diffusion keeps every layer between that and X. Under linfs the layers are
    fixed and x = 0. A tendency that added water without the surface values would leave X·x."""
    held = _run(pi, name, pi.rate, n_steps=1)
    x = 0.0 if name == "linfs" else DT * pi.rate / np.asarray(held.hnode)[:, 0]
    if name != "linfs":
        assert np.abs(x).max() > 1e-4, "the tendency barely changes the top layer; the test has no power"
    for field, value in (("T", T0), ("S", S0)):
        moved = np.abs(np.where(pi.wet, np.asarray(getattr(held, field)) - value, 0.0)).max(axis=1)
        # the column solve rounds by up to ~levels·eps of the value
        assert np.all(moved <= value * x ** 2 + pi.wet.shape[1] * EPS * value), field


@pytest.mark.parametrize("name", FREE_SURFACES)
def test_a_zero_tendency_leaves_the_state_unchanged(pi, name):
    assert_state_unchanged(pi.stock[name], _run(pi, name, np.zeros_like(pi.rate)), "a zero tendency",
                           probe=lambda: _run(pi, name, 1e-8 * pi.rate))


def test_the_gradient_reaches_the_tendency_and_agrees_with_central_differences(pi):
    """The gradient of the mean cubed rise of the sea surface with respect to the tendency's amplitude must match
    central differences. Cubed because the rise is nearly linear in the amplitude, which would leave the central
    differences nothing to check (``assert_matches_central_differences``)."""
    stock = pi.stock["zstar"].eta_n

    def loss(amplitude):
        rise = _run(pi, "zstar", amplitude * jnp.asarray(pi.rate)).eta_n - stock
        return jnp.sum(pi.area * (rise / (STEPS * DT * RATE)) ** 3) / pi.area.sum()

    gradient = float(jax.grad(loss)(jnp.asarray(1.0)))
    assert gradient > 0.0, "a larger tendency must raise the surface where it is positive, which is most of pi"
    assert_matches_central_differences(gradient, loss, 1.0, 0.2)


# ---- single precision -------------------------------------------------------------------------------------------------
def _single_steps(pi, check_mixing=False):
    """Two single-precision zstar steps with a float64 tendency, as a caller working in double precision would pass
    it, forced by a constant atmosphere (PP mixing, no sea ice), so the model's own water flux is there too. Returns
    the state, or with `check_mixing` the code lines that mix float32 and float64 implicitly."""
    mesh, nodes = pi.mesh, int(pi.mesh.nod2D)
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    static = _static_from_mesh(mesh, runoff_node=np.zeros(nodes), a_ice=np.zeros(nodes))
    sf = PR.cast_tree(constant_air(s0, tair=np.asarray(s0.T[:, 0]) - 1.5, shortwave=180.0, longwave=330.0, rain=3e-8))
    m32, fs, p = PR.cast_tree(mesh), PR.cast_tree(static), PR.cast_tree(Params.defaults())
    op = PR.cast_tree(ssh.build_ssh_operator(mesh, dt=DT, precond_variant=1))
    st = jax.device_put(PR.cast_state(s0))
    rate = jnp.asarray(pi.rate, jnp.float64)

    def go(st, rate):
        for i in range(2):
            st = stepmod.step(st, m32, op, None, p, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                              forcing_static=fs, ale_cfg=AleConfig(), tendencies=HeldTendencies(eta_n=rate))
        return st

    if check_mixing:
        return implicit_promotions(lambda: jax.make_jaxpr(go)(st, rate))
    with PR.scope("single"):
        return PR.jit(go, "single")(st, rate)


def test_single_precision_steps_have_no_implicit_promotion(pi):
    mixed = _single_steps(pi, check_mixing=True)
    assert not mixed, sorted(set(mixed))


def test_single_precision_steps_stay_float32_and_finite(pi):
    assert_single_state(_single_steps(pi))


# ---- the guards -------------------------------------------------------------------------------------------------------
def test_guards():
    field = jnp.zeros((4,))
    state = SimpleNamespace(eta_n=field)
    check = functools.partial(stepmod._checked_tendencies, st=state, halo_ctx=None, ice_cfg=None, step_forcing=None)
    held = HeldTendencies(eta_n=field)
    assert check(held) is held
    with pytest.raises(ValueError, match="tendencies.eta_n has shape"):
        check(HeldTendencies(eta_n=field[:3]))
    with pytest.raises(NotImplementedError, match="cavities"):
        check(held, cavity_cfg=object())
    with pytest.raises(NotImplementedError, match="REcoM"):
        check(held, recom_cfg=object())
    # the other fields are not limited by these
    warming = HeldTendencies(T=jnp.zeros((4, 3)))
    state = SimpleNamespace(T=warming.T)
    assert stepmod._checked_tendencies(warming, state, halo_ctx=None, ice_cfg=None, step_forcing=None,
                                       cavity_cfg=object(), recom_cfg=object()) is warming
