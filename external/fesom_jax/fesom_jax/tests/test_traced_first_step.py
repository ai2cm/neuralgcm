"""``step`` with a traced ``is_first_step`` (a JAX boolean) on the pi mesh.

A traced flag gives each phase's step, so one compiled program serves both: a ``lax.scan`` can carry the flag, and a
vmapped batch can mix the phases.

Each comparison is between two compiled programs, which XLA may round differently (a run-time AB2 weight is not
contracted like a constant one). So, as in ``_identity_gates``, a difference is judged against a scale measured in the
same test: what the flag itself changes, a first step against a later one from the same state. The mesh, operator and
stress are arguments of every jitted variant, since closing over them compiles yet another program.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, ic, ssh, ssh_se
from fesom_jax import step as stepmod
from fesom_jax.ale import AleConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.ssh_se import SeConfig

DT = 1800.0
SPINUP_STEPS = 6          # 3 h of wind from rest, so the AB2 history the flag weighs is not zero
STEPS = 4
FREE_SURFACES = {"cg": None, "split_explicit": AleConfig(split_explicit=SeConfig(M=20))}

# Two programs' states must agree to this fraction of what the flag changes: a step in the wrong phase differs by the
# whole of it, rounding by about 1e-15 of it.
FRACTION_OF_FLAG_EFFECT = 1e-6

_static_step = jax.jit(stepmod.step, static_argnames=("dt", "is_first_step", "ale_cfg"))


@jax.jit
def _traced_cg_step(state, mesh, op, stress, first):
    return stepmod.step(state, mesh, op, stress, dt=DT, is_first_step=first)


@jax.jit
def _traced_se_step(state, mesh, op, stress, first):
    return stepmod.step(state, mesh, op, stress, dt=DT, is_first_step=first, ale_cfg=FREE_SURFACES["split_explicit"])


_TRACED = {"cg": _traced_cg_step, "split_explicit": _traced_se_step}


def _gap(a, b):
    """The largest difference between two states, each field's relative to its largest magnitude in ``b``."""
    gaps = []
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        scale = np.abs(y).max(initial=0.0)
        gaps.append(np.abs(x - y).max(initial=0.0) / (scale if scale > 0 else 1.0))
    return max(gaps)


def _assert_same_step(got, want, flag_effect):
    gap = _gap(got, want)
    assert gap <= FRACTION_OF_FLAG_EFFECT * flag_effect, f"states differ by {gap:.2e}; the flag changes {flag_effect:.2e}"


@pytest.fixture(scope="module")
def spun_up_on_pi_mesh():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = ssh_se.with_tables(load_mesh())
    op = ssh.build_ssh_operator(mesh, dt=DT)
    stress = forcing.surface_stress(mesh)
    rest = ic.initial_state(mesh)
    starts = {"cg": rest, "split_explicit": ssh_se.cold_start(rest, mesh)}
    spun_up, flag_effect = {}, {}
    for name, ale in FREE_SURFACES.items():
        state = starts[name]
        for i in range(SPINUP_STEPS):
            state = _static_step(state, mesh, op, stress, dt=DT, is_first_step=(i == 0), ale_cfg=ale)
        spun_up[name] = state
        flag_effect[name] = _gap(_static_step(state, mesh, op, stress, dt=DT, is_first_step=True, ale_cfg=ale),
                                 _static_step(state, mesh, op, stress, dt=DT, is_first_step=False, ale_cfg=ale))
        assert flag_effect[name] > 0, f"{name}: the flag changes nothing here, so no comparison can fail"
    return mesh, op, stress, spun_up, flag_effect


@pytest.mark.parametrize("name", list(FREE_SURFACES))
def test_a_traced_flag_gives_each_phases_step(spun_up_on_pi_mesh, name):
    mesh, op, stress, spun_up, flag_effect = spun_up_on_pi_mesh
    for flag in (True, False):
        traced = _TRACED[name](spun_up[name], mesh, op, stress, jnp.asarray(flag))
        static = _static_step(spun_up[name], mesh, op, stress, dt=DT, is_first_step=flag, ale_cfg=FREE_SURFACES[name])
        _assert_same_step(traced, static, flag_effect[name])


@pytest.mark.parametrize("name", list(FREE_SURFACES))
def test_one_scan_carrying_the_flag_matches_an_eager_first_step(spun_up_on_pi_mesh, name):
    # from the spun-up state: from rest, with no AB2 history, a first step and a later one are the same
    mesh, op, stress, spun_up, flag_effect = spun_up_on_pi_mesh
    ale = FREE_SURFACES[name]

    @jax.jit
    def eager_first(state, mesh, op, stress):
        state = stepmod.step(state, mesh, op, stress, dt=DT, is_first_step=True, ale_cfg=ale)
        body = lambda s, _: (stepmod.step(s, mesh, op, stress, dt=DT, is_first_step=False, ale_cfg=ale), None)  # noqa: E731
        return jax.lax.scan(body, state, None, length=STEPS - 1)[0]

    @jax.jit
    def carried_flag(state, mesh, op, stress):
        def body(carry, _):
            state, first = carry
            return (stepmod.step(state, mesh, op, stress, dt=DT, is_first_step=first, ale_cfg=ale),
                    jnp.asarray(False)), None
        return jax.lax.scan(body, (state, jnp.asarray(True)), None, length=STEPS)[0][0]

    _assert_same_step(carried_flag(spun_up[name], mesh, op, stress), eager_first(spun_up[name], mesh, op, stress),
                      flag_effect[name])


def test_a_vmapped_batch_may_hold_both_phases(spun_up_on_pi_mesh):
    mesh, op, stress, spun_up, flag_effect = spun_up_on_pi_mesh
    state = spun_up["cg"]
    batch = jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), state)
    batched = jax.vmap(lambda s, m, o, x, f: stepmod.step(s, m, o, x, dt=DT, is_first_step=f),
                       in_axes=(0, None, None, None, 0))
    stepped = jax.jit(batched)(batch, mesh, op, stress, jnp.asarray([True, False]))
    for index, flag in enumerate((True, False)):
        member = jax.tree.map(lambda leaf: leaf[index], stepped)
        _assert_same_step(member, _static_step(state, mesh, op, stress, dt=DT, is_first_step=flag), flag_effect["cg"])
