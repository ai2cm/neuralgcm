"""The air's heights (``StepForcing.z_wind``, ``z_tair``, ``z_shum``) on pi, under a constant air state.

Both forced paths (open water and sea ice) pass the heights to the bulk formulae, 10 m heights match unset ones,
sharding copies the heights to every device, and bad heights are refused.
"""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, partit, pp, shard_mesh, ssh
from fesom_jax import step as stepmod
from fesom_jax.ice import IceConfig
from fesom_jax.ice_step import ice_surface_step
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.surface_forcing import _static_from_mesh, compute_surface_fluxes
from fesom_jax.tests._checks import assert_same_change, assert_state_unchanged
from fesom_jax.tests._constant_air import constant_air

DT = 1800.0
# All differ from 10 m (the default) and from each other, so a height passed in the wrong slot shows.
HEIGHTS = dict(z_wind=3.0, z_tair=2.0, z_shum=6.0)


@pytest.fixture(scope="module")
def pi():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    s0 = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    s0 = dataclasses.replace(s0, uvnode=pp.compute_vel_nodes(mesh, s0.uv))
    zero = np.zeros(int(mesh.nod2D))
    sf = constant_air(s0, tair=np.asarray(s0.T[:, 0]) - 1.5, shortwave=180.0, longwave=330.0, rain=3e-8)
    return SimpleNamespace(mesh=mesh, s0=s0, sf=sf, static=_static_from_mesh(mesh, runoff_node=zero, a_ice=zero),
                           op=ssh.build_ssh_operator(mesh, dt=DT))


def _with_heights(sf, **heights):
    return sf._replace(**{name: jnp.asarray(value) for name, value in heights.items()})


def _stack(sf, steps):
    return jax.tree.map(lambda field: np.stack([np.asarray(field)] * steps), sf)


def _two_devices(mesh):
    return partit.synth_block_partition(mesh.nod2D, mesh.elem2D, mesh.edge2D, 2)


def _bulk(pi, **heights):
    s0, sf = pi.s0, pi.sf
    return forcing.bulk_surface_fluxes(pi.mesh, sf.u_air, sf.v_air, sf.shum, sf.shortwave, sf.longwave, sf.Tair,
                                       sf.prec_rain, sf.prec_snow, s0.T[:, 0], s0.uvnode[:, 0, 0],
                                       s0.uvnode[:, 0, 1], **heights)


def _assert_path_uses_heights(pi, path, what):
    """Setting HEIGHTS changes ``path``'s stress and heat flux exactly as it changes the bulk formulae's."""
    unset, given = path(pi.sf), path(_with_heights(pi.sf, **HEIGHTS))
    bulk_unset, bulk_given = _bulk(pi), _bulk(pi, **HEIGHTS)
    names = ("stress_node_surf", "heat_flux")
    expected = SimpleNamespace(**{name: getattr(unset, name) + getattr(bulk_given, name) - getattr(bulk_unset, name)
                                  for name in names})
    assert_same_change(given, expected, unset, names, what)


def test_open_water_path_uses_the_heights(pi):
    _assert_path_uses_heights(
        pi, lambda sf: compute_surface_fluxes(pi.mesh, pi.s0, sf, pi.static, dt=DT), "compute_surface_fluxes")


def test_sea_ice_path_uses_the_heights(pi):
    """No ice forms over the warm start, so the ice step's ocean fluxes are the open water's."""
    _assert_path_uses_heights(
        pi, lambda sf: ice_surface_step(IceConfig(), pi.mesh, pi.s0, sf, pi.static, dt=DT), "ice_surface_step")


@functools.partial(jax.jit, static_argnames=("ice_cfg",))
def _two_steps(state, sf, static, mesh, op, *, ice_cfg):
    for i in range(2):
        state = stepmod.step(state, mesh, op, None, Params.defaults(), dt=DT, is_first_step=(i == 0),
                             step_forcing=sf, forcing_static=static, ice_cfg=ice_cfg)
    return state


@pytest.mark.parametrize("ice_cfg", [None, IceConfig()], ids=["open_water", "sea_ice"])
def test_10_m_heights_match_unset_ones(pi, ice_cfg):
    def run(sf):
        return _two_steps(pi.s0, sf, pi.static, pi.mesh, pi.op, ice_cfg=ice_cfg)

    ten = {name: 10.0 for name in HEIGHTS}
    assert_state_unchanged(run(pi.sf), run(_with_heights(pi.sf, **ten)), "heights of 10 m",
                           probe=lambda: run(_with_heights(pi.sf, **{name: 10.0 * (1 + 1e-9) for name in HEIGHTS})))


def test_sharding_copies_the_heights_to_every_device(pi):
    """Heights are per-step scalars: every device gets all of them, while node fields are split."""
    steps = 3
    heights = {name: np.arange(steps) + value for name, value in HEIGHTS.items()}
    sharded = shard_mesh.partition_step_forcing(_stack(pi.sf, steps)._replace(**heights), _two_devices(pi.mesh))
    for name, value in heights.items():
        np.testing.assert_array_equal(np.asarray(getattr(sharded, name)), value, err_msg=name)
    assert np.asarray(sharded.Tair).shape[:2] == (2, steps), "the node fields are split between the devices"


def test_good_heights_pass_the_check(pi):
    forcing.check_air_heights(_with_heights(pi.sf, **HEIGHTS))


@pytest.mark.parametrize("bad", [0.0, -2.0, np.nan, np.inf])
@pytest.mark.parametrize("name", list(HEIGHTS))
def test_bad_heights_are_refused(pi, name, bad):
    """One bad step in a stack is refused, by the check and by sharding."""
    stack = _stack(pi.sf, 2)._replace(**{**HEIGHTS, name: np.array([HEIGHTS[name], bad])})
    with pytest.raises(ValueError, match=rf"{name} .* at step 1 "):
        forcing.check_air_heights(stack)
    with pytest.raises(ValueError, match=name):
        shard_mesh.partition_step_forcing(stack, _two_devices(pi.mesh))
