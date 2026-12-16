"""``fesom_jax.rotation`` on pi: vectors between east/north and the model's rotated frame.

* At nodes and element centroids, the frame's x axis points along increasing rotated longitude, found independently
  by differencing the inverse coordinate rotation.
* A turn into the frame and back returns the vector, and both keep its length.
* The node frame is the JRA55 reader's table, and the rotated coordinates are the mesh's stored ones.
* The turns jit, vmap and differentiate, take level fields with ``axis=0``, and keep float32 float32.

``test_jra55.py`` checks the turn into the frame (``jra55._vector_g2r``) against FESOM2's C output on CORE2, but only
where that data is installed, and only that path: nodes, the last axis, float64 NumPy. These tests need only the
packaged pi mesh, and also cover the turn back (``coupled.ocean.r2g``), element frames, ``axis=0``, float32 and
jit/vmap/grad. Without the C output, the turn into the frame is pinned by the round trip, which ties it to the turn
back, whose direction is checked independently.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fesom_jax import jra55, rotation
from fesom_jax import precision as PR
from fesom_jax.mesh import DEFAULT_PI_MESH_DIR, load_mesh

# Central differences over STEP radians: truncation ~STEP**2, rounding ~eps/STEP (2e-10), both well below the atol.
STEP = 1e-6
DIRECTION_ATOL = 1e-8


@pytest.fixture(scope="module")
def mesh():
    if not DEFAULT_PI_MESH_DIR.is_dir():
        pytest.skip(f"pi mesh export missing: {DEFAULT_PI_MESH_DIR}")
    return load_mesh()


def _rotated_x_in_geographic(rot_lon, rot_lat):
    """The unit vector along increasing rotated longitude, as (east, north), by central differences."""
    lon_plus, lat_plus = rotation.geographic_coordinates(rot_lon + STEP, rot_lat)
    lon_minus, lat_minus = rotation.geographic_coordinates(rot_lon - STEP, rot_lat)
    _, lat = rotation.geographic_coordinates(rot_lon, rot_lat)
    east = np.cos(lat) * np.angle(np.exp(1j * (lon_plus - lon_minus)))
    north = lat_plus - lat_minus
    length = np.hypot(east, north)
    return east / length, north / length


def _random_vectors(count, seed=0, leading=()):
    east, north = np.random.default_rng(seed).normal(size=(2,) + tuple(leading) + (count,))
    return east, north


def test_the_frames_x_axis_points_along_the_rotated_longitude_at_nodes_and_elements(mesh):
    frames = {"nodes": (rotation.node_frame(mesh), np.asarray(mesh.coord_nod2D)),
              "elements": (rotation.element_frame(mesh),
                           np.stack([np.asarray(mesh.elem_center_x), np.asarray(mesh.elem_center_y)], axis=-1))}
    for name, (frame, rotated) in frames.items():
        # away from the rotated poles, where the rotated longitude is undefined
        usable = np.cos(rotated[:, 1]) > 1e-3
        expected_east, expected_north = _rotated_x_in_geographic(rotated[usable, 0], rotated[usable, 1])
        unit = np.ones(rotated.shape[0])
        east, north = rotation.to_geographic(unit, 0.0 * unit, frame)
        np.testing.assert_allclose(east[usable], expected_east, atol=DIRECTION_ATOL, err_msg=name)
        np.testing.assert_allclose(north[usable], expected_north, atol=DIRECTION_ATOL, err_msg=name)
        # the frame really turns vectors here: its x axis is not east at most points
        assert np.median(np.abs(north[usable])) > 0.05, name


def test_turning_into_the_frame_and_back_returns_the_vector_and_keeps_its_length(mesh):
    for frame in (rotation.node_frame(mesh), rotation.element_frame(mesh)):
        count = frame.sin_lat.shape[0]
        east, north = _random_vectors(count)
        u, v = rotation.to_model_frame(east, north, frame)
        np.testing.assert_allclose(np.hypot(u, v), np.hypot(east, north), rtol=1e-14)
        assert np.abs(u - east).max() > 0.1, "the turn must move the components"
        back_east, back_north = rotation.to_geographic(u, v, frame)
        np.testing.assert_allclose(back_east, east, atol=1e-14)
        np.testing.assert_allclose(back_north, north, atol=1e-14)


def test_the_node_frame_is_the_jra55_readers_table_and_the_coordinates_the_meshs(mesh):
    geographic, rotated = np.asarray(mesh.geo_coord_nod2D), np.asarray(mesh.coord_nod2D)
    frame = rotation.node_frame(mesh)
    for ours, reader in zip(frame.trig, jra55._g2r_trig(geographic[:, 0], geographic[:, 1], rotated[:, 0],
                                                         rotated[:, 1])):
        np.testing.assert_array_equal(ours, reader)
    lon, lat = rotation.rotated_coordinates(geographic[:, 0], geographic[:, 1])
    np.testing.assert_allclose(np.angle(np.exp(1j * (lon - rotated[:, 0]))), 0.0, atol=1e-9)
    np.testing.assert_allclose(lat, rotated[:, 1], atol=1e-9)


def test_the_turns_trace_vmap_and_differentiate(mesh):
    frame = jax.tree.map(jnp.asarray, rotation.node_frame(mesh))
    east, north = (jnp.asarray(values) for values in _random_vectors(mesh.nod2D, seed=1, leading=(3,)))
    eager = rotation.to_model_frame(east, north, frame)
    jitted = jax.jit(rotation.to_model_frame)(east, north, frame)
    mapped = jax.vmap(rotation.to_model_frame, in_axes=(0, 0, None))(east, north, frame)
    for values in (jitted, mapped):
        np.testing.assert_allclose(np.asarray(values), np.asarray(eager), atol=1e-14)
    # the frame is orthonormal, so the turn's vector-Jacobian product is the turn back
    a, b = (jnp.asarray(values) for values in _random_vectors(mesh.nod2D, seed=2))

    def projection(east, north):
        u, v = rotation.to_model_frame(east, north, frame)
        return jnp.sum(u * a + v * b)

    gradient = jax.grad(projection, argnums=(0, 1))(east[0], north[0])
    expected = rotation.to_geographic(a, b, frame)
    for got, want in zip(gradient, expected):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-14)


def test_axis_zero_turns_level_fields_point_by_point(mesh):
    frame = rotation.node_frame(mesh)
    levels = 5
    east, north = (values.T for values in _random_vectors(mesh.nod2D, seed=3, leading=(levels,)))   # [nod2D, levels]
    u, v = rotation.to_model_frame(east, north, frame, axis=0)
    for level in range(levels):
        want = rotation.to_model_frame(east[:, level], north[:, level], frame)
        np.testing.assert_array_equal(u[:, level], want[0])
        np.testing.assert_array_equal(v[:, level], want[1])


def test_float32_stays_float32(mesh):
    frame = rotation.node_frame(mesh)
    east, north = _random_vectors(mesh.nod2D, seed=4)
    wide = rotation.to_geographic(east, north, frame)
    narrow = rotation.to_geographic(jnp.asarray(east, jnp.float32), jnp.asarray(north, jnp.float32),
                                    jax.tree.map(jnp.asarray, PR.cast_tree(frame)))
    for got, want in zip(narrow, wide):
        assert got.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(got, np.float64), want, atol=5e-6)
