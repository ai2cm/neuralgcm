"""Tests for the held momentum tendency, ``uv`` of ``step``'s ``tendencies``, on pi.

The main check: a field equal to the extra harmonic viscosity ``gamma0_h = nu`` on the start state must reproduce
``ViscConfig(gamma0_h=nu)`` over a step, which holds only if the hook adds its term where the viscosity's goes.
Single-precision steps must stay float32."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, ic, momentum, ssh
from fesom_jax import precision as PR
from fesom_jax import step as stepmod
from fesom_jax.config import ViscConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.step import HeldTendencies
from fesom_jax.surface_forcing import _static_from_mesh
from fesom_jax.tests._checks import (assert_matches_central_differences, assert_same_change, assert_single_state,
                                     assert_state_unchanged, implicit_promotions)
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
NU = 0.05                 # harmonic coefficient [m/s], ViscConfig.gamma0_h units
PROBE_NU = 1e-8 * NU      # a negligible tendency: the GPU scale of the zero-tendency check
SPINUP_STEPS = 24         # 12 h of wind from rest, so the velocity field has structure
STEPS = 4


def harmonic_acceleration(mesh, uv, nu):
    """The acceleration that raising ``ViscConfig.gamma0_h`` to ``nu`` adds to the model's own horizontal viscosity
    (``momentum.horizontal_viscosity``) at the velocity ``uv``."""
    zero = jnp.zeros_like(uv)
    raised = momentum.horizontal_viscosity(mesh, uv, zero, dt=DT, visc_cfg=ViscConfig(gamma0_h=nu))
    stock = momentum.horizontal_viscosity(mesh, uv, zero, dt=DT, visc_cfg=ViscConfig())
    return (raised - stock) / DT


def _tendencies(held):
    """``step``'s ``tendencies`` for the momentum field `held`, or for none."""
    return None if held is None else HeldTendencies(uv=held)


@functools.partial(jax.jit, static_argnames=("visc_cfg", "n_steps", "cold_start"))
def _advance(state, held, mesh, op, stress, *, visc_cfg, n_steps, cold_start=False):
    params, tendencies = Params.defaults(), _tendencies(held)
    if cold_start:
        state = stepmod.step(state, mesh, op, stress, params, dt=DT, is_first_step=True,
                             visc_cfg=visc_cfg, tendencies=tendencies)
        n_steps -= 1
    body = lambda s, _: (stepmod.step(s, mesh, op, stress, params, dt=DT,      # noqa: E731
                                      visc_cfg=visc_cfg, tendencies=tendencies), None)
    return jax.lax.scan(body, state, None, length=n_steps)[0]


@pytest.fixture(scope="module")
def setup():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    op = ssh.build_ssh_operator(mesh, dt=DT)
    stress = forcing.surface_stress(mesh)
    state = _advance(ic.initial_state(mesh, blob=False), None, mesh, op, stress,
                     visc_cfg=ViscConfig(), n_steps=SPINUP_STEPS, cold_start=True)
    return SimpleNamespace(mesh=mesh, op=op, stress=stress, state=state)


def _run(setup, held=None, visc_cfg=ViscConfig(), n_steps=STEPS):
    return _advance(setup.state, held, setup.mesh, setup.op, setup.stress, visc_cfg=visc_cfg, n_steps=n_steps)


def _harmonic_at_start(setup, nu):
    """The field that stands in for ``gamma0_h = nu`` over one step: the extra viscosity on the start state."""
    return harmonic_acceleration(setup.mesh, setup.state.uv, nu)


def test_a_held_harmonic_tendency_reproduces_the_harmonic_viscosity_for_a_step(setup):
    stock = _run(setup, n_steps=1)
    viscosity = _run(setup, visc_cfg=ViscConfig(gamma0_h=NU), n_steps=1)
    held = _run(setup, _harmonic_at_start(setup, NU), n_steps=1)
    # eta_n: the term went through the SSH solve
    assert_same_change(held, viscosity, stock, ("uv", "eta_n", "w"), f"the held field against gamma0_h = {NU}")


def test_a_zero_tendency_leaves_the_state_unchanged(setup):
    assert_state_unchanged(_run(setup), _run(setup, jnp.zeros_like(setup.state.uv)), "a zero tendency",
                           probe=lambda: _run(setup, _harmonic_at_start(setup, PROBE_NU)))


def test_the_gradient_reaches_the_tendency_and_agrees_with_central_differences(setup):
    """The gradient of the cubed change in kinetic energy with respect to the field's amplitude must match central
    differences. Cubed because the kinetic energy is nearly linear in the amplitude, which would leave the central
    differences nothing to check (``assert_matches_central_differences``)."""
    mesh = setup.mesh
    vol = jnp.where(mesh.elem_layer_mask, setup.state.helem, 0.0) * mesh.elem_area[:, None]
    unit = _harmonic_at_start(setup, 1.0)

    def kinetic_energy(nu):
        uv = _run(setup, nu * unit, n_steps=2).uv
        return jnp.sum(0.5 * jnp.sum(uv ** 2, axis=-1) * vol) / jnp.sum(vol)

    stock = kinetic_energy(jnp.asarray(0.0))
    loss = lambda nu: (kinetic_energy(nu) - stock) ** 3        # noqa: E731
    gradient = float(jax.grad(loss)(jnp.asarray(NU)))
    assert gradient < 0.0, "extra harmonic viscosity must lower the kinetic energy"
    assert_matches_central_differences(gradient, loss, NU, 0.1 * NU)


# ---- single precision -------------------------------------------------------------------------------------------------
def _single_steps(setup, held, check_mixing=False):
    """Two single-precision steps with the field `held`, forced by a constant atmosphere (PP mixing, no sea ice).
    Returns the state, or with `check_mixing` the code lines that mix float32 and float64 implicitly."""
    mesh, nodes = setup.mesh, int(setup.mesh.nod2D)
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    static = _static_from_mesh(mesh, runoff_node=np.zeros(nodes), a_ice=np.zeros(nodes))
    sf = PR.cast_tree(constant_air(s0, tair=np.asarray(s0.T[:, 0]) - 1.5, shortwave=180.0, longwave=330.0))
    m32, fs, p = PR.cast_tree(mesh), PR.cast_tree(static), PR.cast_tree(Params.defaults())
    op = PR.cast_tree(ssh.build_ssh_operator(mesh, dt=DT, precond_variant=1))
    st = jax.device_put(PR.cast_state(s0))

    def go(st, held):
        for i in range(2):
            st = stepmod.step(st, m32, op, None, p, dt=DT, is_first_step=(i == 0), step_forcing=sf,
                              forcing_static=fs, tendencies=_tendencies(held))
        return st

    if check_mixing:
        return implicit_promotions(lambda: jax.make_jaxpr(go)(st, held))
    with PR.scope("single"):
        return PR.jit(go, "single")(st, held)


def _float64_field(setup):
    """A held field in float64, as a caller working in double precision would pass it: 1e-7 m/s² everywhere."""
    return jnp.full(setup.state.uv.shape, 1e-7, jnp.float64)


def test_single_precision_steps_have_no_implicit_promotion(setup):
    mixed = _single_steps(setup, _float64_field(setup), check_mixing=True)
    assert not mixed, sorted(set(mixed))


def test_single_precision_steps_stay_float32_and_finite(setup):
    assert_single_state(_single_steps(setup, _float64_field(setup)))


# ---- the increment and the guards -------------------------------------------------------------------------------------
def test_the_increment_is_masked_to_the_wet_layers_and_takes_the_right_hand_sides_dtype():
    mesh = SimpleNamespace(elem_layer_mask=jnp.asarray([[True, True, False], [True, False, False]]))
    acceleration = jnp.arange(12.0).reshape((2, 3, 2))
    out = stepmod._uv_increment(mesh, acceleration, jnp.zeros((2, 3, 2)), dt=DT)
    expected = np.where(np.asarray(mesh.elem_layer_mask)[..., None], DT * np.asarray(acceleration), 0.0)
    np.testing.assert_array_equal(np.asarray(out), expected)
    single = stepmod._uv_increment(mesh, acceleration, jnp.zeros((2, 3, 2), jnp.float32), dt=DT)
    assert single.dtype == jnp.float32


def test_step_refuses_a_field_it_could_broadcast(setup):
    """``step`` itself must run the guards: without them, a field with one velocity component would be broadcast to
    both."""
    one_component = HeldTendencies(uv=jnp.zeros(setup.state.uv.shape[:2] + (1,)))
    with pytest.raises(ValueError, match="tendencies.uv has shape"):
        stepmod.step(setup.state, setup.mesh, setup.op, setup.stress, Params.defaults(), dt=DT,
                     tendencies=one_component)


def test_guards():
    field = jnp.zeros((2, 3, 2))
    state = SimpleNamespace(uv=field)
    check = functools.partial(stepmod._checked_tendencies, st=state, ice_cfg=None, step_forcing=None)
    held = HeldTendencies(uv=field)
    assert check(held, halo_ctx=None) is held
    # nothing set is accepted anywhere, and adds nothing
    assert check(None, halo_ctx=object()) == HeldTendencies()
    assert check(HeldTendencies(), halo_ctx=object()) == HeldTendencies()
    with pytest.raises(NotImplementedError, match="dense"):
        check(held, halo_ctx=object())
    with pytest.raises(ValueError, match="shape"):
        check(HeldTendencies(uv=field[..., 0]), halo_ctx=None)
