"""The momentum-tendency seam (``Params.uv_tendency``, ``step._uv_tendency_increment``) on pi.

A tendency equal to what raising the harmonic viscosity ``gamma0_h`` to ``nu`` adds, computed by
``momentum.horizontal_viscosity`` itself, reproduces ``ViscConfig(gamma0_h=nu)``: only if the seam adds
``dt·tendency`` where the viscosity's increment goes (explicit, before the implicit vertical viscosity and the SSH
solve). A zero tendency leaves the state unchanged; the gradient reaches the tendency's parameter and agrees with
central differences; the guards raise."""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import tree_util

from fesom_jax import forcing, ic, momentum, ssh
from fesom_jax import step as stepmod
from fesom_jax.config import ViscConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.tests._checks import assert_matches_central_differences, assert_same_change, assert_state_unchanged

DT = 1800.0
NU = 0.05                 # harmonic coefficient [m/s], ViscConfig.gamma0_h units
PROBE_NU = 1e-8 * NU      # a negligible tendency: the GPU scale of the zero-tendency check
SPINUP_STEPS = 24         # 12 h of wind from rest, so the velocity field has structure
STEPS = 4


@dataclasses.dataclass(frozen=True)
class HarmonicTendency:
    """The acceleration that raising ``ViscConfig.gamma0_h`` to ``nu`` adds to the model's own horizontal viscosity
    (``momentum.horizontal_viscosity``). ``nu`` is the one parameter (a pytree leaf)."""
    nu: jax.Array

    def __call__(self, mesh, state):
        zero = jnp.zeros_like(state.uv)
        raised = momentum.horizontal_viscosity(mesh, state.uv, zero, dt=DT, visc_cfg=ViscConfig(gamma0_h=self.nu))
        stock = momentum.horizontal_viscosity(mesh, state.uv, zero, dt=DT, visc_cfg=ViscConfig())
        return (raised - stock) / DT


tree_util.register_dataclass(HarmonicTendency, data_fields=["nu"], meta_fields=[])


@functools.partial(jax.jit, static_argnames=("visc_cfg", "n_steps", "cold_start"))
def _advance(state, params, mesh, op, stress, *, visc_cfg, n_steps, cold_start=False):
    if cold_start:
        state = stepmod.step(state, mesh, op, stress, params, dt=DT, is_first_step=True,
                             visc_cfg=visc_cfg)
        n_steps -= 1
    body = lambda s, _: (stepmod.step(s, mesh, op, stress, params, dt=DT,      # noqa: E731
                                      visc_cfg=visc_cfg), None)
    return jax.lax.scan(body, state, None, length=n_steps)[0]


@pytest.fixture(scope="module")
def setup():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    op = ssh.build_ssh_operator(mesh, dt=DT)
    stress = forcing.surface_stress(mesh)
    state = _advance(ic.initial_state(mesh, blob=False), Params.defaults(), mesh, op, stress,
                     visc_cfg=ViscConfig(), n_steps=SPINUP_STEPS, cold_start=True)
    return SimpleNamespace(mesh=mesh, op=op, stress=stress, state=state)


def _run(setup, params, visc_cfg=ViscConfig(), n_steps=STEPS):
    return _advance(setup.state, params, setup.mesh, setup.op, setup.stress,
                    visc_cfg=visc_cfg, n_steps=n_steps)


def _with(tendency):
    return dataclasses.replace(Params.defaults(), uv_tendency=tendency)


def test_default_is_none_and_a_tendency_adds_one_leaf():
    assert Params.defaults().uv_tendency is None
    stock = len(jax.tree_util.tree_leaves(Params.defaults()))
    assert len(jax.tree_util.tree_leaves(_with(HarmonicTendency(jnp.asarray(NU))))) == stock + 1


def test_harmonic_tendency_reproduces_the_harmonic_viscosity_stage(setup):
    stock = _run(setup, Params.defaults())
    viscosity = _run(setup, Params.defaults(), ViscConfig(gamma0_h=NU))
    seam = _run(setup, _with(HarmonicTendency(jnp.asarray(NU))))
    # eta_n: the term went through the SSH solve
    assert_same_change(seam, viscosity, stock, ("uv", "eta_n", "w"), f"the seam against gamma0_h = {NU}")


def test_zero_tendency_leaves_the_state_unchanged(setup):
    assert_state_unchanged(_run(setup, Params.defaults()), _run(setup, _with(HarmonicTendency(jnp.asarray(0.0)))),
                           "a zero tendency", probe=lambda: _run(setup, _with(HarmonicTendency(jnp.asarray(PROBE_NU)))))


def test_gradient_reaches_the_tendency_parameter(setup):
    mesh = setup.mesh
    vol = jnp.where(mesh.elem_layer_mask, setup.state.helem, 0.0) * mesh.elem_area[:, None]

    def kinetic_energy(nu):
        uv = _run(setup, _with(HarmonicTendency(nu)), n_steps=2).uv
        return jnp.sum(0.5 * jnp.sum(uv ** 2, axis=-1) * vol) / jnp.sum(vol)

    gradient = float(jax.grad(kinetic_energy)(jnp.asarray(NU)))
    assert gradient < 0.0, "extra harmonic viscosity must lower the kinetic energy"
    assert_matches_central_differences(gradient, kinetic_energy, NU, 0.1 * NU)


def test_guards():
    mesh = SimpleNamespace(elem_layer_mask=jnp.ones((2, 3), bool))
    like = jnp.zeros((2, 3, 2))
    with pytest.raises(NotImplementedError):
        stepmod._uv_tendency_increment(mesh, lambda m, s: jnp.zeros(like.shape), None, like, dt=DT,
                                       halo_ctx=object())
    with pytest.raises(ValueError, match="shape"):
        stepmod._uv_tendency_increment(mesh, lambda m, s: jnp.zeros((2, 3)), None, like, dt=DT,
                                       halo_ctx=None)
    acceleration = jnp.arange(12.0).reshape(like.shape)
    mesh = SimpleNamespace(elem_layer_mask=jnp.asarray([[True, True, False], [True, False, False]]))
    out = stepmod._uv_tendency_increment(mesh, lambda m, s: acceleration, None, like, dt=DT,
                                         halo_ctx=None)
    expected = np.where(np.asarray(mesh.elem_layer_mask)[..., None], DT * np.asarray(acceleration), 0.0)
    np.testing.assert_array_equal(np.asarray(out), expected)


def test_the_increment_takes_the_right_hand_sides_dtype():
    """A float64 tendency in a single-precision step adds a float32 increment, so the momentum stays float32."""
    mesh = SimpleNamespace(elem_layer_mask=jnp.ones((2, 3), bool))
    like = jnp.zeros((2, 3, 2), jnp.float32)
    out = stepmod._uv_tendency_increment(mesh, lambda m, s: jnp.full(like.shape, 1e-7, jnp.float64), None, like,
                                         dt=DT, halo_ctx=None)
    assert out.dtype == jnp.float32
