"""The salinity floor: the step's (``step(salinity_floor=)``) and the sea ice's salinity divisor.

The sea ice's virtual-salt fresh water divides by the surface salinity ``rsss`` (FESOM2's ``(rsss - Sice) / rsss``
and the flooding's ``Sice / rsss``), in the standalone and the coupled sea ice. Expected values here come from those
formulae by hand: at or above ``S_FLOOR`` the fresh water and its derivative are FESOM2's, and below it the divisor is
``S_FLOOR``, so the derivative stays bounded down to zero salinity in single and double precision.

The step raises every wet cell's salinity to its floor and touches nothing else: a run with a floor equals a run with
a floor below every cell with the floor applied afterwards. The default is FESOM2's 0.5 psu, and zero is refused.
"""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, ice_thermo, ssh
from fesom_jax import step as stepmod
from fesom_jax.config import S_FLOOR
from fesom_jax.coupled import flux
from fesom_jax.ice import IceConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.tests._checks import assert_state_unchanged

DT = 1800.0
CFG = IceConfig(ice_dt=DT)
REFERENCE_SSS = 34.0
# Each value is a few floating-point operations on terms of the size of the largest one.
ROUNDING = 64 * np.finfo(np.float64).eps
# Salinities below, at and above S_FLOOR; zero and 1e-30 are where an unfloored 1/rsss**2 overflows or is NaN.
BELOW, AT_AND_ABOVE = [0.0, 1e-30, 0.2], [S_FLOOR, 5.0]


def _divisor(rsss):
    return max(rsss, S_FLOOR)


def _divisor_slope(rsss):
    """d(divisor)/d(rsss): 0 below S_FLOOR, 1 from it up, as FESOM2's at S_FLOOR (where step() clamps)."""
    return 0.0 if rsss < S_FLOOR else 1.0


def _virtual_salt(growth, flooding, rsss):
    """The fresh water that divides by the salinity: the growth's ``-growth (rsss - Sice) / d`` and the flooding's
    ``flooding Sice / d``, with ``growth`` and ``flooding`` the ice gained by each, as fresh water."""
    return (-growth * (rsss - CFG.Sice) + flooding * CFG.Sice) / _divisor(rsss)


def _virtual_salt_slope(growth, flooding, rsss, d_growth=0.0, d_flooding=0.0):
    """d(_virtual_salt)/d(rsss) by the quotient rule, with growth and flooding changing at d_growth and d_flooding,
    and the size of its terms (for a rounding tolerance)."""
    d, d_slope = _divisor(rsss), _divisor_slope(rsss)
    top_terms = (-growth * (rsss - CFG.Sice), flooding * CFG.Sice)
    d_top_terms = (-d_growth * (rsss - CFG.Sice), -growth, d_flooding * CFG.Sice)
    slope = sum(d_top_terms) / d - sum(top_terms) * d_slope / d**2
    size = sum(map(abs, d_top_terms)) / d + sum(map(abs, top_terms)) * d_slope / d**2
    return slope, size


# ---------------------------------------------------------------------------------------------------------------
# the standalone sea ice (ice_thermo.therm_ice_cell)


def _cell(rsss, *, growing, dtype=jnp.float64):
    """One cell on the virtual-salt path. Growing: snowy ice in a polar night, so the ice thickens and the snow's
    weight floods it. Not growing: open water under warm air, so no ice forms and the growth is exactly zero."""
    c = lambda x: jnp.asarray(x, dtype)              # noqa: E731
    if growing:   # a polar night, with water at its freezing point
        air = dict(h=c(1.0), hsn=c(0.5), A=c(0.8), Ta=c(-30.0), fsh=c(0.0), flo=c(150.0),
                   T_oc=ice_thermo.tfrez(CFG, c(34.0)))
    else:
        air = dict(h=c(0.0), hsn=c(0.0), A=c(0.0), Ta=c(10.0), fsh=c(50.0), flo=c(250.0), T_oc=c(5.0))
    return ice_thermo.therm_ice_cell(
        CFG, qa=c(2e-3), rain=c(0.0), snow=c(0.0), runo=c(0.0), rsss=rsss,
        ug=c(6.0), ustar=c(0.012), S_oc=c(34.0), ch=c(1.3e-3), ce=c(1.3e-3), t=c(-3.0), lid_clo=c(0.5),
        use_virt_salt=True, **air)


def _cell_gains(out):
    """The ice the cell gained by growth (thdgr) and by flooding (iflice), as fresh water [m/s]."""
    return out.thdgr * CFG.rhoice / CFG.rhowat, out.iflice * CFG.rhoice / CFG.rhowat


@pytest.mark.parametrize("rsss", BELOW + AT_AND_ABOVE)
def test_ice_fresh_water_divides_by_the_floored_salinity(rsss):
    """FESOM2's formula at or above S_FLOOR, and the same with S_FLOOR as the divisor below it. The other terms do not
    depend on rsss, so they cancel against a cell at REFERENCE_SSS."""
    ref, out = _cell(jnp.float64(REFERENCE_SSS), growing=True), _cell(jnp.float64(rsss), growing=True)
    assert float(out.thdgr) > 0.0 and float(out.iflice) > 0.0, "the ice must grow and flood, or the test shows less"
    assert (float(out.thdgr), float(out.iflice)) == (float(ref.thdgr), float(ref.iflice))
    growth, flooding = (float(x) for x in _cell_gains(out))
    expected = _virtual_salt(growth, flooding, rsss) - _virtual_salt(growth, flooding, REFERENCE_SSS)
    scale = (growth * (REFERENCE_SSS + CFG.Sice) + flooding * CFG.Sice) / S_FLOOR + abs(float(ref.fw))
    np.testing.assert_allclose(float(out.fw) - float(ref.fw), expected, rtol=0.0, atol=ROUNDING * scale)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["single", "double"])
@pytest.mark.parametrize("growing", [True, False], ids=["growing", "no_growth"])
@pytest.mark.parametrize("rsss", BELOW + AT_AND_ABOVE)
def test_ice_fresh_water_derivative_is_fesom2s_from_the_floor_up_and_bounded_below(rsss, growing, dtype):
    """Below S_FLOOR the divisor is constant, so d(fw)/d(rsss) is -growth / S_FLOOR, zero without growth. Unfloored,
    1/rsss**2 overflows at a tiny salinity and a zero growth times it is NaN."""
    grad = jax.grad(lambda r: _cell(r, growing=growing, dtype=dtype).fw)(jnp.asarray(rsss, dtype))
    out = _cell(jnp.asarray(rsss, dtype), growing=growing, dtype=dtype)
    assert out.fw.dtype == dtype and grad.dtype == dtype
    expected, size = _virtual_salt_slope(*(float(x) for x in _cell_gains(out)), rsss)
    np.testing.assert_allclose(float(grad), expected, rtol=0.0, atol=64 * np.finfo(dtype).eps * size)


# ---------------------------------------------------------------------------------------------------------------
# the coupled sea ice (coupled.flux.thermo_cpl, mode F), where the divisor is the ocean's surface salinity itself


def _coupled(S, *, growing, use_virt_salt):
    """One coupled cell at surface salinity S, without snowfall or sublimation (so only growth and flooding change
    the ice). Growing: snowy ice losing heat to the air, so it thickens and floods. Not growing: warm open water."""
    c = lambda x: jnp.asarray(x, jnp.float64)        # noqa: E731
    z = c(0.0)
    if growing:
        ice = dict(A=c(0.8), h=c(1.0), hsn=c(0.5), T_oc=c(-1.8))
        heat = dict(heat_oce=c(-200.0), heat_ico=c(-100.0), tsk_ico=c(250.0))
    else:
        ice = dict(A=z, h=z, hsn=z, T_oc=c(5.0))
        heat = dict(heat_oce=c(200.0), heat_ico=z, tsk_ico=c(275.0))
    cf = flux.CplForcing(taux_oce=z, tauy_oce=z, taux_ico=z, tauy_ico=z, prec_rain=z, prec_snow=z, evap=z, subl=z,
                         heat_swo=z, Ssurf_month=c(34.0), chl=z, **heat)
    return flux.thermo_cpl(CFG, flux.FluxConfig(), ice_temp_old=c(260.0), apnd=z, hpnd=z, ipnd=z, S_oc=S, cf=cf,
                           runo=z, geo_lat=c(80.0), non_cavity=jnp.asarray(True), dt=DT,
                           use_virt_salt=use_virt_salt, **ice)


def _coupled_gains(S, *, growing):
    """The ice gained by growth and by flooding, as fresh water [m/s]: the ice ends at h + (growth + flooding) dt."""
    out = _coupled(S, growing=growing, use_virt_salt=True)
    h0 = 1.0 if growing else 0.0
    growth, total = out.thdgr, (out.m_ice - h0) / DT
    return growth * CFG.rhoice / CFG.rhowat, (total - growth) * CFG.rhoice / CFG.rhowat


def _coupled_virtual_salt(S, *, growing):
    """fw on the virtual-salt path less fw on the real-salt path, which does not divide by the salinity and has the
    same growth: what is left is the growth's ``-growth (S - Sice - d) / d`` and the flooding's term."""
    virtual, real = (_coupled(S, growing=growing, use_virt_salt=v).flx_fw for v in (True, False))
    return virtual - real


@pytest.mark.parametrize("S", BELOW + AT_AND_ABOVE)
def test_coupled_ice_fresh_water_divides_by_the_floored_salinity(S):
    got = float(_coupled_virtual_salt(jnp.float64(S), growing=True))
    growth, flooding = (float(x) for x in _coupled_gains(jnp.float64(S), growing=True))
    assert growth > 0.0 and flooding > 0.0, "the ice must grow and flood, or the test shows less"
    expected = _virtual_salt(growth, flooding, S) + growth     # less the real-salt path's -growth
    scale = (growth * (S + CFG.Sice + _divisor(S)) + flooding * CFG.Sice) / _divisor(S)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=ROUNDING * scale)


# Zero is left out: the coupled freezing point's sqrt(S**3) has no derivative there, apart from the divisor.
@pytest.mark.parametrize("growing", [True, False], ids=["growing", "no_growth"])
@pytest.mark.parametrize("S", BELOW[1:] + AT_AND_ABOVE)
def test_coupled_ice_fresh_water_derivative_is_fesom2s_from_the_floor_up_and_bounded_below(S, growing):
    """The salinity also moves the freezing point, so the growth and flooding change with it; their derivatives come
    from the code, and the divisor's part from the quotient rule."""
    S = jnp.float64(S)
    grad = float(jax.grad(lambda s: _coupled_virtual_salt(s, growing=growing))(S))
    growth, flooding = (float(x) for x in _coupled_gains(S, growing=growing))
    d_growth, d_flooding = (float(x) for x in jax.jacfwd(lambda s: _coupled_gains(s, growing=growing))(S))
    slope, size = _virtual_salt_slope(growth, flooding, float(S), d_growth, d_flooding)
    expected = slope + d_growth                                # less the real-salt path's -growth
    np.testing.assert_allclose(grad, expected, rtol=0.0, atol=ROUNDING * (size + abs(d_growth)))


# ---------------------------------------------------------------------------------------------------------------
# the step's floor (step(salinity_floor=))


FRESH = 0.01  # psu, the salinity of the fresh column, below the floors tried
BELOW_EVERY_CELL = 1e-6  # psu, a floor no cell reaches in one step from FRESH (checked), so it changes nothing


@pytest.fixture(scope="module")
def pi():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    wet = np.asarray(mesh.node_layer_mask)
    fresh = np.argmax(wet.sum(axis=1))                 # the deepest column
    S = np.asarray(s0.S).copy()
    S[fresh] = np.where(wet[fresh], FRESH, S[fresh])
    return SimpleNamespace(mesh=mesh, s0=dataclasses.replace(s0, S=jnp.asarray(S)), wet=wet, fresh=fresh,
                           op=ssh.build_ssh_operator(mesh, dt=DT), stress=forcing.surface_stress(mesh))


@functools.partial(jax.jit, static_argnames=("floor",))
def _step(state, mesh, op, stress, *, floor):
    floor_kw = {} if floor is None else dict(salinity_floor=floor)
    return stepmod.step(state, mesh, op, stress, Params.defaults(), dt=DT, is_first_step=True, **floor_kw)


def _run(pi, floor):
    return _step(pi.s0, pi.mesh, pi.op, pi.stress, floor=floor)


@pytest.mark.parametrize("floor", [None, 0.3, 0.05], ids=["default", "0.3", "0.05"])
def test_the_floor_raises_wet_cells_and_changes_nothing_else(pi, floor):
    """None leaves the argument out, to check the default is FESOM2's 0.5 psu."""
    level = 0.5 if floor is None else floor
    unfloored = _run(pi, BELOW_EVERY_CELL)
    S0 = np.asarray(unfloored.S)
    assert np.all(S0[pi.wet] > BELOW_EVERY_CELL), "the reference run was floored"
    assert np.any(S0[pi.wet] < level), "no cell is fresher than the floor: the test would show nothing"
    expected = dataclasses.replace(unfloored, S=jnp.asarray(np.where(pi.wet, np.maximum(S0, level), S0)))
    assert_state_unchanged(expected, _run(pi, floor), f"floor {level}",
                           probe=lambda: _run(pi, level * (1 + 1e-9)))


def test_a_floor_below_s_floor_keeps_fresher_water(pi):
    S = np.asarray(_run(pi, 0.05).S)[pi.fresh][pi.wet[pi.fresh]]
    assert np.all(S >= 0.05) and np.any(S < S_FLOOR)


@pytest.mark.parametrize("floor", [0.0, -0.1, float("nan"), float("inf")])
def test_a_floor_that_is_not_finite_and_positive_is_refused(pi, floor):
    with pytest.raises(ValueError, match="salinity_floor"):
        _run(pi, floor)
