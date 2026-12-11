"""The held sea-ice tendency (``step``'s ``ice_tendency``, ``step._ice_tendency_fields``,
``ice_step._add_ice_tendency``) on pi, with its seeded sea ice under a constant cold air state (no forcing files),
mEVP, PP mixing.

A zero tendency leaves the state unchanged. A tendency of the ice volume or the snow volume, added after the
advection and before the cut-off and the thermodynamics, changes that volume by ``ice_dt·rate`` node by node wherever
the ice is thick enough that the thermodynamics' growth barely depends on it, for a rate that varies from node to
node. A large negative snow tendency leaves no snow below zero: the floor, which the cut-off does not apply to snow on
ice, holds it at zero. A cover tendency is bounded by the cut-off: nothing leaves [0, 1], a large positive one only
raises the cover against the step without it, and a large negative one only lowers the cover and the ice and clears
the snow. Beyond the advection's reach of the ice, a cover and ice-volume tendency make no ice, unless
``IceConfig.tendency_creates_ice``; the new ice has the tendency's volume and the lead-closing cover. The gradient
of the mean ice volume with respect to the tendency's amplitude agrees with central differences. The guards raise,
the absent forcing and the coupled ice step among them."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import ice_step, ssh
from fesom_jax import step as stepmod
from fesom_jax.ice import IceConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.surface_forcing import _static_from_mesh
from fesom_jax.tests._checks import assert_matches_central_differences, assert_state_unchanged
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
ICE = IceConfig(whichEVP=1, ice_dt=DT)
RATE_M = 2e-6                # m/s of ice or snow volume: 3.6 mm a step at most
FILL = 1.0                   # 1/s of cover: fills any ice in a step
CLEAR = -1.0                 # 1/s of cover: clears any ice in a step


@pytest.fixture(scope="module")
def pi():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=True)
    a0 = np.asarray(s0.a_ice)
    assert (a0 > 0).any(), "pi's start holds no sea ice; the test has no power"
    static = _static_from_mesh(mesh, runoff_node=np.zeros(int(mesh.nod2D)), a_ice=a0)
    sf = constant_air(s0, tair=-20.0, shortwave=50.0, longwave=200.0)    # cold, so that the ice grows
    pi = SimpleNamespace(mesh=mesh, s0=s0, sf=sf, static=static, a0=a0, m0=np.asarray(s0.m_ice),
                         op=ssh.build_ssh_operator(mesh, dt=DT))
    pi.stock = _run(pi)
    return pi


@functools.partial(jax.jit, static_argnames=("n_steps", "ice_cfg"))
def _advance(state, params, tendency, mesh, op, sf, static, *, n_steps, ice_cfg):
    for i in range(n_steps):
        state = stepmod.step(state, mesh, op, None, params, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                             forcing_static=static, ice_cfg=ice_cfg, ice_tendency=tendency)
    return state


def _run(pi, tendency=None, n_steps=1, ice_cfg=ICE):
    return _advance(pi.s0, Params.defaults(), tendency, pi.mesh, pi.op, pi.sf, pi.static, n_steps=n_steps,
                    ice_cfg=ice_cfg)


def _on_nodes(pi, value):
    return jnp.full(pi.a0.shape, value)


def test_a_zero_tendency_leaves_the_state_unchanged(pi):
    zero = {key: _on_nodes(pi, 0.0) for key in stepmod.ICE_TENDENCY_KEYS}
    assert_state_unchanged(pi.stock, _run(pi, zero), "a zero tendency",
                           probe=lambda: _run(pi, {**zero, "m_ice": _on_nodes(pi, 1e-8 * RATE_M)}))


def _varying(pi, rate):
    """`rate` scaled from node to node, between a quarter and the whole of it, so that a field added at the wrong
    nodes shows."""
    lon = np.asarray(pi.mesh.geo_coord_nod2D)[:, 0]
    return rate * (0.625 + 0.375 * np.cos(3.0 * lon))


@pytest.mark.parametrize("key", ["m_ice", "m_snow"])
def test_a_volume_tendency_adds_ice_dt_times_its_rate(pi, key):
    stock = pi.stock
    rate = _varying(pi, RATE_M)
    held = _run(pi, {key: jnp.asarray(rate)})
    added = np.asarray(getattr(held, key)) - np.asarray(getattr(stock, key))
    # thick, full ice: its growth, under 1 mm a step and inversely proportional to the thickness, changes by under
    # 0.2 % of the 3.6 mm added (1 mm · 3.6 mm / 0.5 m), well within 1 %
    thick = (pi.a0 > 0.5) & (pi.m0 > 0.5)
    assert thick.sum() >= 10, "too little thick ice on pi's start; the test has no power"
    np.testing.assert_allclose(added[thick], rate[thick] * DT, rtol=0.01)
    # and none where there was no ice, which the cut-off clears again (no cover)
    np.testing.assert_array_equal(added[(pi.a0 == 0) & (np.asarray(stock.a_ice) == 0)], 0.0)


def test_a_negative_snow_tendency_is_floored_at_zero(pi):
    # the cut-off zeroes snow only where the ice goes, so on ice the floor alone keeps the snow from going negative
    cleared = _run(pi, {"m_snow": _on_nodes(pi, CLEAR)})
    snow = np.asarray(cleared.m_snow)
    assert snow.min() == 0.0
    np.testing.assert_array_equal(snow[pi.a0 > 0], 0.0)
    assert np.asarray(cleared.m_ice)[pi.a0 > 0].min() > 0.0, "the snow tendency removed the ice too"


def test_a_cover_tendency_is_bounded_by_the_cut_off(pi):
    filled = _run(pi, {"a_ice": _on_nodes(pi, FILL)})
    cleared = _run(pi, {"a_ice": _on_nodes(pi, CLEAR)})
    iced = pi.a0 > 0
    a_stock, a_filled, a_cleared = (np.asarray(state.a_ice) for state in (pi.stock, filled, cleared))
    for a in (a_filled, a_cleared):
        assert np.all((a >= 0.0) & (a <= 1.0))
    # against the step without it: filling only raises the cover, clearing only lowers the cover and the ice (the
    # cut-off takes all of it; the cold air may freeze a little new ice after it) and leaves no snow
    assert np.all(a_filled[iced] >= a_stock[iced]) and np.any(a_filled[iced] > a_stock[iced])
    assert np.all(a_cleared[iced] <= a_stock[iced]) and np.any(a_cleared[iced] < a_stock[iced])
    assert np.all(np.asarray(cleared.m_ice)[iced] <= np.asarray(pi.stock.m_ice)[iced])
    np.testing.assert_array_equal(np.asarray(cleared.m_snow)[iced], 0.0)


def _beyond_reach_of_the_ice(pi):
    """The nodes more than two rings of elements from pi's starting ice, beyond its advection's reach in one step,
    and without ice after the stock step. Two rings by the FCT scheme (``ice_adv._fem_fct``): the low-order solution
    spreads one ring, and the limiter bounds each node by the values over its elements' vertices, one ring more."""
    elements = np.asarray(pi.mesh.elem_nodes)
    near = pi.a0 > 0
    for _ in range(2):
        near = near.copy()
        near[elements[near[elements].any(axis=1)].ravel()] = True
    return ~near & (np.asarray(pi.stock.a_ice) == 0)


def test_only_tendency_creates_ice_makes_ice_beyond_the_ice(pi):
    tendency = {"a_ice": _on_nodes(pi, 1e-4), "m_ice": _on_nodes(pi, 1e-4)}       # 0.18 of cover and 0.18 m a step
    away = _beyond_reach_of_the_ice(pi)
    kept = _run(pi, tendency)
    created = _run(pi, tendency, ice_cfg=ICE._replace(tendency_creates_ice=True))
    np.testing.assert_array_equal(np.asarray(kept.a_ice)[away], 0.0)
    assert np.any(np.asarray(created.a_ice)[away] > 0)


def test_new_ice_has_the_tendency_volume_and_the_lead_closing_cover():
    """``_add_ice_tendency`` alone, on four nodes: ice, and below the cut-off (leftovers of the advection it would
    clear) under a positive, a negative and a zero tendency."""
    a = jnp.asarray([0.5, 3e-4, 3e-4, 3e-4])
    m = jnp.asarray([1.0, 5e-10, 5e-10, 5e-10])
    snow = jnp.asarray([0.0, 5e-4, 5e-4, 5e-4])
    lid_clo = jnp.asarray([0.5, 0.25, 0.5, 0.5])
    tendency = {"a_ice": jnp.full(4, 1e-5), "m_ice": jnp.asarray([1e-5, 1e-5, -1e-5, 0.0]),
                "m_snow": jnp.full(4, 1e-5)}
    for creates in (False, True):
        a1, m1, s1 = ice_step._add_ice_tendency(ICE._replace(tendency_creates_ice=creates), tendency, a, m, snow,
                                                lid_clo)
        # the ice gains each tendency, the same with or without new ice
        np.testing.assert_allclose([a1[0], m1[0], s1[0]], [0.5 + DT * 1e-5, 1.0 + DT * 1e-5, DT * 1e-5])
        if not creates:   # the leftovers pass to the cut-off untouched
            for new, old in ((a1, a), (m1, m), (s1, snow)):
                np.testing.assert_array_equal(np.asarray(new)[1:], np.asarray(old)[1:])
            continue
        # from none: only a positive ice-volume tendency makes ice, of its volume and lead-closing cover, no snow
        np.testing.assert_allclose([a1[1], m1[1]], [DT * 1e-5 / 0.25, DT * 1e-5])
        np.testing.assert_array_equal(np.concatenate([a1[2:], m1[2:], s1[1:]]), 0.0)


def test_the_gradient_reaches_the_tendency_and_agrees_with_central_differences(pi):
    """d(mean cubed ice volume after two steps)/d(amplitude) of a uniform ice-volume tendency. Cubed: the volume is
    nearly linear in the amplitude, and its cube gives the central differences a truncation error far above the
    rounding (``assert_matches_central_differences``)."""
    area = np.asarray(pi.mesh.areasvol)[:, 0]

    def loss(amplitude):
        state = _run(pi, {"m_ice": amplitude * jnp.ones(pi.a0.shape)}, n_steps=2)
        return jnp.sum(area * state.m_ice ** 3) / area.sum()

    gradient = float(jax.grad(loss)(jnp.asarray(RATE_M)))
    assert np.isfinite(gradient) and gradient != 0.0
    assert_matches_central_differences(gradient, loss, RATE_M, 2e-7)


def test_the_guards_raise(pi):
    nodes = pi.a0.shape
    with pytest.raises(ValueError, match="needs the sea ice"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros(nodes)}, None, nodes, pi.sf, halo_ctx=None)
    with pytest.raises(ValueError, match="unknown keys"):
        stepmod._ice_tendency_fields({"u_ice": jnp.zeros(nodes)}, ICE, nodes, pi.sf, halo_ctx=None)
    with pytest.raises(ValueError, match="has shape"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros((3,))}, ICE, nodes, pi.sf, halo_ctx=None)
    with pytest.raises(TypeError, match="must be a dict"):
        stepmod._ice_tendency_fields([jnp.zeros(nodes)], ICE, nodes, pi.sf, halo_ctx=None)
    with pytest.raises(ValueError, match="needs a forcing"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros(nodes)}, ICE, nodes, None, halo_ctx=None)
    with pytest.raises(ValueError, match="is None"):
        stepmod._ice_tendency_fields({"a_ice": None}, ICE, nodes, pi.sf, halo_ctx=None)
    with pytest.raises(ValueError, match="tendency_creates_ice"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros(nodes)}, ICE._replace(tendency_creates_ice=True), nodes,
                                     pi.sf, halo_ctx=None)

    class _Coupled:
        COUPLED_FLUX = True

    with pytest.raises(NotImplementedError, match="coupled"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros(nodes)}, ICE, nodes, _Coupled(), halo_ctx=None)
    with pytest.raises(NotImplementedError, match="dense"):
        stepmod._ice_tendency_fields({"a_ice": jnp.zeros(nodes)}, ICE, nodes, pi.sf, halo_ctx=object())
    assert stepmod._ice_tendency_fields(None, None, nodes, pi.sf, halo_ctx=None) is None
