"""Tests for prescribed surface fluxes, ``PrescribedFluxes``, on pi from a start spun up under the analytical wind.

The main checks: the fluxes given are the fluxes applied, and the stress, heat and water do not follow the state.
Uniform heat changes the heat content by ``Q·dt·area`` in one step, fresh water changes each column's salt by the
virtual salt flux it implies, and zstar steps gain the heat and volume given and no salt. The shortwave profile, a
stress alone and ``Params.surface_adj`` match the model's forced and analytical paths. KPP and TKE run on the fluxes,
and single-precision steps stay float32."""

from __future__ import annotations

import dataclasses
import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import forcing, pp, ssh
from fesom_jax import precision as PR
from fesom_jax import step as stepmod
from fesom_jax.ale import AleConfig
from fesom_jax.cavity import CavityConfig
from fesom_jax.config import CHL_CONST, VCPW
from fesom_jax.forcing import BULK_ALBW
from fesom_jax.ice import IceConfig
from fesom_jax.integrate import integrate
from fesom_jax.kpp import KppConfig
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh
from fesom_jax.params import Params
from fesom_jax.phc_ic import PACKAGED_PI_IC_DIR, cold_start_state
from fesom_jax.surface_forcing import (PrescribedFluxes, _static_from_mesh, compute_surface_fluxes,
                                       surface_fluxes_from_prescribed)
from fesom_jax.tests._checks import assert_same_change, assert_single_state, implicit_promotions
from fesom_jax.tests._constant_air import constant_air
from fesom_jax.tke import TkeConfig

DT = 1800.0
SPINUP_STEPS = 24            # 12 h of analytical wind from the cold start, so the surface current has structure
STEPS = 4
HEAT = 150.0                 # W/m², into the ocean
EPS = np.finfo(np.float64).eps
# The share of the net shortwave that penetrates below the surface (FESOM2's two-band split), and so the share
# that stays in the surface heat flux
PENETRATING = 0.54


@functools.partial(jax.jit, static_argnames=("n_steps", "first", "kpp_cfg", "tke_cfg", "ale_cfg"))
def _advance(state, mesh, op, stress, step_forcing, params, *, n_steps, first=False, kpp_cfg=None, tke_cfg=None,
             ale_cfg=None):
    def one(s, is_first):
        return stepmod.step(s, mesh, op, stress, params, dt=DT, is_first_step=is_first, step_forcing=step_forcing,
                            kpp_cfg=kpp_cfg, tke_cfg=tke_cfg, ale_cfg=ale_cfg)
    if first:
        state = one(state, True)
        n_steps -= 1
    return jax.lax.scan(lambda s, _: (one(s, False), None), state, None, length=n_steps)[0]


@pytest.fixture(scope="module")
def setup():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    mesh = load_mesh()
    op = ssh.build_ssh_operator(mesh, dt=DT)
    start = cold_start_state(mesh, PACKAGED_PI_IC_DIR, xp=np, seed_sea_ice=False)
    state = _advance(start, mesh, op, forcing.surface_stress(mesh), None, Params.defaults(), n_steps=SPINUP_STEPS,
                     first=True)
    lon, lat = np.asarray(mesh.geo_coord_nod2D).T
    fields = dict(
        tau_x=jnp.asarray(0.1 * np.cos(lat) * np.cos(2.0 * lat)),
        tau_y=jnp.asarray(0.04 * np.sin(lon) * np.cos(lat)),
        heat_nonsolar=jnp.asarray(60.0 + 40.0 * np.sin(lat) * np.cos(lon)),
        shortwave_net=jnp.asarray(220.0 * np.cos(lat) ** 2),
        freshwater=jnp.asarray(1.0e-7 * (np.cos(3.0 * lat) + 0.5 * np.sin(lon))))
    wet = np.asarray(mesh.node_layer_mask)
    return SimpleNamespace(mesh=mesh, op=op, state=state, fields=fields, wet=wet, levels=wet.shape[1],
                           area=np.asarray(mesh.areasvol)[:, 0])


def _fluxes(setup, **fields):
    """A PrescribedFluxes with the given fields, zero fluxes elsewhere and no chlorophyll given."""
    zero = jnp.zeros(setup.mesh.nod2D)
    return PrescribedFluxes(**{**dict(tau_x=zero, tau_y=zero, heat_nonsolar=zero, shortwave_net=zero,
                                      freshwater=zero), **fields})


def _run(setup, step_forcing, n_steps=1, *, stress=None, params=None, **configs):
    return _advance(setup.state, setup.mesh, setup.op, stress, step_forcing,
                    Params.defaults() if params is None else params, n_steps=n_steps, **configs)


def _volumes(setup, state):
    """Each node's and layer's volume [nod2D, nl] in ``state``, zero below the sea floor."""
    return np.where(setup.wet, np.asarray(state.hnode, np.float64) * np.asarray(setup.mesh.areasvol), 0.0)


def _content(setup, state, name):
    return float(np.sum(_volumes(setup, state) * np.asarray(getattr(state, name), np.float64)))


def _rounding(setup, state, name):
    """How far a value of tracer ``name`` may be off after a step: it leaves a column solve rounded by up to
    ~levels·eps of the column's largest."""
    return setup.levels * EPS * float(np.abs(np.asarray(getattr(state, name))).max())


def _refreshed(setup, state):
    """``state`` with its surface current refreshed from its velocity, as the step does before the surface fluxes."""
    return dataclasses.replace(state, uvnode=pp.compute_vel_nodes(setup.mesh, state.uv))


# ---- what the fluxes given apply -------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["heat_nonsolar", "shortwave_net"])
def test_uniform_heat_changes_the_heat_content_by_q_dt_area(setup, name):
    """One step under the linear free surface, against the same step with no heat: the heat changes the density
    only after the step has moved the water, so the difference of the two is the heat given, wherever in the column
    the step puts it."""
    base = _run(setup, _fluxes(setup))
    heated = _run(setup, _fluxes(setup, **{name: jnp.full(setup.mesh.nod2D, HEAT)}))
    volumes = _volumes(setup, setup.state)
    added = VCPW * float(np.sum(volumes * np.asarray(heated.T - base.T)))
    expected = HEAT * DT * float(setup.area.sum())
    # each difference is off by up to two values' rounding; the sum of the N differences rounds by ~N·eps of itself
    bound = VCPW * 2 * _rounding(setup, base, "T") * volumes.sum() + setup.wet.sum() * EPS * expected
    assert abs(added - expected) <= bound, (added, expected, bound)


def test_freshwater_under_linfs_is_the_virtual_salt_flux(setup):
    """Each column's salt changes by dt·area·(−S_top·freshwater, less its area-weighted global mean), so the total
    salt is unchanged; the fresh water dilutes where it falls most."""
    freshwater = setup.fields["freshwater"]
    base = _run(setup, _fluxes(setup))
    freshened = _run(setup, _fluxes(setup, freshwater=freshwater))
    volumes = _volumes(setup, setup.state)
    column = np.sum(volumes * np.asarray(freshened.S - base.S), axis=1)
    virtual_salt = -np.asarray(setup.state.S[:, 0]) * np.asarray(freshwater)
    virtual_salt = virtual_salt - np.sum(virtual_salt * setup.area) / setup.area.sum()
    expected = DT * setup.area * virtual_salt
    rounding = 2 * _rounding(setup, base, "S")
    assert np.all(np.abs(column - expected) <= rounding * volumes.sum(axis=1))
    assert abs(column.sum()) <= rounding * volumes.sum()
    assert column[np.argmax(np.asarray(freshwater))] < 0.0, "fresh water must freshen where it falls most"


@pytest.mark.parametrize("freshwater", [False, True], ids=["heat", "freshwater"])
def test_under_zstar_steps_gain_the_heat_and_volume_given_and_no_salt(setup, freshwater):
    """Several zstar steps of the stress, heat and shortwave, with or without fresh water (a net gain, so the volume
    changes): the volume changes by the fresh water given and the salt not at all; without fresh water the heat
    content changes by the heat given. (With it, the fresh water also brings its heat at the sea-surface temperature
    of each step.)"""
    fields = {k: v for k, v in setup.fields.items() if k != "freshwater"}
    if freshwater:
        fields["freshwater"] = setup.fields["freshwater"] + 3.0e-8
    end = _run(setup, _fluxes(setup, **fields), STEPS, ale_cfg=AleConfig())
    start = setup.state
    total_volume = _volumes(setup, start).sum()

    salt = _content(setup, end, "S") - _content(setup, start, "S")
    assert abs(salt) <= STEPS * _rounding(setup, end, "S") * total_volume

    # each step's surface height adds up its node's few edge transports and the fresh water, rounding by up to
    # ~10·eps of the largest height
    volume = float(np.sum(np.asarray(end.eta_n - start.eta_n) * setup.area))
    volume_bound = STEPS * 10 * EPS * float(np.abs(np.asarray(end.eta_n)).max()) * setup.area.sum()
    water = STEPS * DT * float(np.sum(np.asarray(fields.get("freshwater", 0.0)) * setup.area))
    assert abs(volume - water) <= volume_bound, (volume, water, volume_bound)
    if freshwater:
        assert abs(water) > 1e3 * volume_bound, "the fresh water given must stand above the rounding"
        return

    heat = VCPW * (_content(setup, end, "T") - _content(setup, start, "T"))
    given = STEPS * DT * float(np.sum(np.asarray(fields["heat_nonsolar"] + fields["shortwave_net"]) * setup.area))
    bound = VCPW * STEPS * _rounding(setup, end, "T") * total_volume
    assert abs(heat - given) <= bound, (heat, given, bound)


def test_under_zstar_fresh_water_gives_no_salt_flux(setup):
    """Under zstar the fresh water enters as volume, so it gives no salt boundary condition at all. (The budget test
    above cannot see this: the virtual salt flux has no global mean, so the total salt would not move either way.)
    Under the linear free surface the same fresh water does give a salt flux."""
    fluxes = _fluxes(setup, freshwater=setup.fields["freshwater"])
    state = _refreshed(setup, setup.state)
    zstar = surface_fluxes_from_prescribed(setup.mesh, state, fluxes, dt=DT, use_virt_salt=False)
    linfs = surface_fluxes_from_prescribed(setup.mesh, state, fluxes, dt=DT, use_virt_salt=True)
    np.testing.assert_array_equal(np.asarray(zstar.bc_S), 0.0)
    np.testing.assert_array_equal(np.asarray(zstar.water_flux), -np.asarray(setup.fields["freshwater"]))
    assert float(jnp.abs(linfs.bc_S).max()) > 0.0, "the linear free surface must give a salt flux"


def test_under_an_ice_shelf_nothing_is_applied(setup):
    """Nodes and elements under an ice shelf (a first wet layer below the top) take none of the fluxes given, while
    the open water does. That includes the elements at the shelf front, whose open-water nodes do take the stress.
    pi has no cavities, so its deep elements south of 60°S are marked as one, with a node under the shelf only when
    every element around it is, as in FESOM2."""
    mesh = setup.mesh
    ev = np.asarray(mesh.elem_nodes)
    lat = np.asarray(mesh.geo_coord_nod2D)[:, 1]
    cavity_elem = (lat[ev].mean(axis=1) < np.deg2rad(-60.0)) & setup.wet[:, 2][ev].all(axis=1)
    top_elem = np.where(cavity_elem, 2, 1)
    top_node = np.full(int(mesh.nod2D), 2)
    np.minimum.at(top_node, ev.ravel(), np.repeat(top_elem, 3))
    cavity_node = top_node > 1
    front = cavity_elem & ~cavity_node[ev].all(axis=1)
    assert cavity_node.sum() >= 10 and front.sum() >= 10, "too few cavity nodes or shelf-front elements on pi"
    shelf = dataclasses.replace(mesh, ulevels=jnp.asarray(top_elem, mesh.ulevels.dtype),
                                ulevels_nod2D=jnp.asarray(top_node, mesh.ulevels_nod2D.dtype))
    bcs = surface_fluxes_from_prescribed(shelf, _refreshed(setup, setup.state), _fluxes(setup, **setup.fields), dt=DT)
    for name, cavity in [("bc_T", cavity_node), ("bc_S", cavity_node), ("heat_flux", cavity_node),
                         ("water_flux", cavity_node), ("stress_node_surf", cavity_node),
                         ("stress_surf", cavity_elem)]:
        applied = np.asarray(getattr(bcs, name))
        np.testing.assert_array_equal(applied[cavity], 0.0, name)
        assert np.any(applied[~cavity] != 0.0), f"the open water must take {name}"
    front_nodes = np.asarray(bcs.stress_node_surf)[ev[front]]                # [front elements, 3 nodes, 2]
    assert np.all(np.any(front_nodes != 0.0, axis=(1, 2))), "each shelf-front element must have a stressed node"


def test_net_shortwave_penetrates_as_on_the_forced_path(setup):
    """The shortwave profile is the forced path's for the downward shortwave that leaves this net shortwave after
    the open-water albedo, so 54 % of the net enters below the surface and the rest stays in the surface heat flux.
    (Mode F hands the net shortwave to the same profile as if downward, so 48.6 % of it penetrates there.)"""
    mesh, net = setup.mesh, setup.fields["shortwave_net"]
    chl = 0.5 + 0.3 * np.cos(np.asarray(mesh.geo_coord_nod2D)[:, 1])     # not the default constant, so it is read
    state = _refreshed(setup, setup.state)
    given = surface_fluxes_from_prescribed(mesh, state, _fluxes(setup, shortwave_net=net, chl=jnp.asarray(chl)), dt=DT)
    zero = np.zeros(int(mesh.nod2D))
    air = constant_air(setup.state, tair=np.asarray(setup.state.T[:, 0]), shortwave=0.0, longwave=0.0, chl=chl)
    air = air._replace(shortwave=net / (1.0 - BULK_ALBW))
    forced = compute_surface_fluxes(mesh, state, air, _static_from_mesh(mesh, runoff_node=zero, a_ice=zero), dt=DT)
    # the same function of the same values on both paths, so to the last few roundings
    np.testing.assert_allclose(np.asarray(given.sw_3d), np.asarray(forced.sw_3d), rtol=4 * EPS, atol=0.0)
    top = jnp.take_along_axis(given.sw_3d, jnp.asarray(mesh.ulevels_nod2D - 1)[:, None], axis=1)[:, 0]
    scale = float(jnp.abs(net).max())
    np.testing.assert_allclose(np.asarray(VCPW * top), np.asarray(PENETRATING * net), rtol=0, atol=8 * EPS * scale)
    np.testing.assert_allclose(np.asarray(given.heat_flux), np.asarray(-(1.0 - PENETRATING) * net), rtol=0,
                               atol=8 * EPS * scale)


def test_an_omitted_chlorophyll_is_the_constant(setup):
    """Without ``chl``, the shortwave is spread in depth as for ``config.CHL_CONST`` at every node."""
    net = setup.fields["shortwave_net"]
    state = _refreshed(setup, setup.state)
    constant = jnp.full(setup.mesh.nod2D, CHL_CONST)
    omitted, given = (surface_fluxes_from_prescribed(setup.mesh, state, _fluxes(setup, shortwave_net=net, **chl), dt=DT)
                      for chl in ({}, {"chl": constant}))
    assert float(jnp.abs(omitted.sw_3d).max()) > 0.0, "the shortwave must penetrate for the profiles to be compared"
    np.testing.assert_array_equal(np.asarray(omitted.sw_3d), np.asarray(given.sw_3d))


def test_the_stress_heat_and_water_applied_do_not_depend_on_the_state(setup):
    """A held PrescribedFluxes applies the same heat, shortwave, fresh water and stress after several steps as at
    the start, where the bulk formulae would follow the drifting SST and current. (The salt boundary condition is
    left out: under the linear free surface it is the virtual salt flux, which uses the surface salinity.)"""
    fluxes = _fluxes(setup, **setup.fields)
    end = _run(setup, fluxes, STEPS)
    start_bc, end_bc = (surface_fluxes_from_prescribed(setup.mesh, _refreshed(setup, state), fluxes, dt=DT)
                        for state in (setup.state, end))
    for name in ("bc_T", "sw_3d", "stress_node_surf", "stress_surf", "heat_flux", "water_flux"):
        np.testing.assert_array_equal(np.asarray(getattr(start_bc, name)), np.asarray(getattr(end_bc, name)), name)


# ---- the step around them --------------------------------------------------------------------------------------------
def test_stress_alone_gives_the_analytical_paths_flow(setup):
    """A node stress with no heat or fresh water, against the analytical path given the element means of the same
    stress."""
    node = jnp.stack([setup.fields["tau_x"], setup.fields["tau_y"]], axis=-1)
    ev = setup.mesh.elem_nodes
    element = (node[ev[:, 0]] + node[ev[:, 1]] + node[ev[:, 2]]) / 3.0
    analytical = _run(setup, None, STEPS, stress=element)
    resting = _run(setup, None, STEPS, stress=jnp.zeros_like(element))
    given = _run(setup, _fluxes(setup, tau_x=setup.fields["tau_x"], tau_y=setup.fields["tau_y"]), STEPS)
    assert_same_change(given, analytical, resting, ("uv", "eta_n", "w", "T", "S"), "the stress given")


def test_a_stack_is_integrated_like_a_step_forcing_stack(setup):
    """``integrate`` scans a PrescribedFluxes stack ``[n_steps, nod2D]`` a step's slice at a time, as one step after
    another with each slice."""
    scales = jnp.asarray([1.0, -0.5, 2.0])
    fluxes = _fluxes(setup, **setup.fields)
    stack = jax.tree.map(lambda field: scales[:, None] * field[None, :], fluxes)
    integrated = integrate(setup.state, setup.mesh, setup.op, None, len(scales), dt=DT, step_forcings=stack)
    stepped = setup.state
    for i in range(len(scales)):
        stepped = _advance(stepped, setup.mesh, setup.op, None, jax.tree.map(lambda field: field[i], stack),
                           Params.defaults(), n_steps=1, first=i == 0)
    unforced = _run(setup, _fluxes(setup), len(scales))
    assert_same_change(integrated, stepped, unforced, ("T", "S", "uv", "eta_n"), "the integrated stack")


def test_surface_adj_adds_to_the_given_fluxes(setup):
    heat = jnp.full(setup.mesh.nod2D, HEAT)
    through_adj = _run(setup, _fluxes(setup), params=dataclasses.replace(Params.defaults(), surface_adj={"heat": heat}))
    given = _run(setup, _fluxes(setup, heat_nonsolar=heat))
    assert_same_change(through_adj, given, _run(setup, _fluxes(setup)), ("T",), "Params.surface_adj's heat")


@pytest.mark.parametrize("configs, read, mixing", [({"kpp_cfg": KppConfig()}, "heat", "Kv"),
                                                   ({"tke_cfg": TkeConfig()}, "stress", "tke")], ids=["kpp", "tke"])
def test_kpp_and_tke_run_on_the_given_fluxes(setup, configs, read, mixing):
    """KPP and TKE need surface forcing (they refuse the analytical path), run on the given fluxes, and read them:
    KPP the heat flux, TKE the stress, its only surface forcing."""
    element = jnp.zeros((setup.mesh.elem2D, 2))
    with pytest.raises(ValueError, match="requires surface forcing"):
        _run(setup, None, stress=element, **configs)
    given = _fluxes(setup, **setup.fields)
    run = _run(setup, given, STEPS, **configs)
    for name in ("T", "S", "uv", "Kv"):
        assert bool(jnp.all(jnp.isfinite(getattr(run, name)))), name
    if read == "heat":
        changed = given._replace(heat_nonsolar=given.heat_nonsolar - 2 * HEAT)
    else:
        changed = given._replace(tau_x=jnp.zeros_like(given.tau_x), tau_y=jnp.zeros_like(given.tau_y))
    # one step from the same state, so a difference comes from the forcing the scheme reads, not from runs that have
    # drifted apart: KPP's diffusivity, and TKE's turbulent kinetic energy (its diffusivity follows a step later)
    first, second = (getattr(_run(setup, fluxes, **configs), mixing) for fluxes in (given, changed))
    assert float(jnp.abs(jnp.where(setup.wet, second - first, 0.0)).max()) > 0.0, f"{mixing} must read the {read}"


@pytest.mark.parametrize("configs", [{}, {"tke_cfg": TkeConfig()}, {"ale_cfg": AleConfig()}],
                         ids=["pp_linfs", "tke_linfs", "pp_zstar"])
def test_a_single_precision_step_has_no_implicit_promotion_and_stays_float32(setup, configs):
    """The check ``test_precision.py`` makes of the forced path: the mesh, operator, state, fluxes and Params cast to
    float32 outside the scope (the layer thicknesses stay float64), two steps traced and run inside it."""
    op = PR.cast_tree(ssh.build_ssh_operator(setup.mesh, dt=DT, precond_variant=1))
    inputs = (jax.device_put(PR.cast_state(setup.state)), PR.cast_tree(setup.mesh), op,
              PR.cast_tree(_fluxes(setup, **setup.fields)), PR.cast_tree(Params.defaults()))

    def go(state, mesh, op, fluxes, params):
        return jax.lax.scan(lambda s, _: (stepmod.step(s, mesh, op, None, params, dt=DT, step_forcing=fluxes,
                                                       **configs), None), state, None, length=2)[0]

    mixed = implicit_promotions(lambda: jax.make_jaxpr(go)(*inputs))
    assert not mixed, sorted(set(mixed))
    with PR.scope("single"):
        assert_single_state(PR.jit(go, "single")(*inputs))


@pytest.mark.parametrize("case, error, match", [
    ("ice", NotImplementedError, "without sea ice"),
    ("halo", NotImplementedError, "dense"),
    ("recom", NotImplementedError, "REcoM"),
    ("cavity", NotImplementedError, "cavity_cfg"),
    ("forcing_adj", ValueError, "forcing_adj"),
    ("forcing_static", ValueError, "forcing_static"),
])
def test_unsupported_combinations_raise(setup, case, error, match):
    mesh = setup.mesh
    params = Params.defaults()
    kwargs = {}
    if case == "ice":
        kwargs["ice_cfg"] = IceConfig()
    elif case == "halo":
        kwargs["halo_ctx"] = SimpleNamespace(exchange=lambda field, kind: field, ssh_halo=None, owned_mask={},
                                             axis_name=None)
    elif case == "recom":
        kwargs["recom_cfg"] = object()
    elif case == "cavity":
        kwargs["cavity_cfg"] = CavityConfig()
    elif case == "forcing_adj":
        params = dataclasses.replace(params, forcing_adj={"Tair": jnp.zeros(mesh.nod2D)})
    else:
        zero = np.zeros(int(mesh.nod2D))
        kwargs["forcing_static"] = _static_from_mesh(mesh, runoff_node=zero, a_ice=zero)
    with pytest.raises(error, match=match):
        stepmod.step(setup.state, mesh, setup.op, None, params, dt=DT, step_forcing=_fluxes(setup), **kwargs)
