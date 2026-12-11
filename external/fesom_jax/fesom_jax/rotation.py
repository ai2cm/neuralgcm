"""Vectors between geographic (east, north) components and the mesh's rotated frame.

fesom-jax computes on FESOM2's rotated mesh: the poles of its frame are moved off the Earth's poles by the Euler
angles of :mod:`fesom_jax.config`, and every vector it holds or takes — the velocities ``State.uv`` (elements) and
``State.uvnode`` (nodes), a :class:`~fesom_jax.surface_forcing.StepForcing`'s wind, a stress handed to the step —
has its components along that frame's local x and y, not along east and north. A caller that exchanges vectors with
anything geographic (an atmosphere, observations, another ocean) turns each one at the boundary:

    frame = rotation.node_frame(mesh)                         # once, on the host
    u, v = rotation.to_model_frame(east, north, frame)        # a geographic stress or wind into the model frame
    east, north = rotation.to_geographic(state.uvnode[:, 0, 0], state.uvnode[:, 0, 1], frame)

:func:`node_frame` and :func:`element_frame` build a :class:`Frame`, the per-point sines and cosines of the
geographic and rotated coordinates and the Euler matrix, once from the mesh (host NumPy, float64). The two vector
functions are elementwise arithmetic on its tables: they trace, jit, vmap and differentiate, run on NumPy arrays as
on JAX arrays, and keep each vector's length. :func:`to_model_frame` is FESOM2's ``vector_g2r`` and
:func:`to_geographic` its ``vector_r2g`` (``gen_modules_rotate_grid.F90``), op for op as the JRA55 reader
(:func:`fesom_jax.jra55._vector_g2r`) and the coupled ocean (:func:`fesom_jax.coupled.ocean.r2g`) compute them, so
their results are bitwise the same. Points sit on the last axis of the vector by default (``[..., n]``, as a
``StepForcing`` stack ``[steps, nod2D]``); ``axis=0`` takes ``[n, ...]``, as the state's ``[nod2D, nl]`` levels.

Elements follow FESOM2's convention: an element's frame is that of its centroid in rotated coordinates
(``Mesh.elem_center_x``, ``elem_center_y``), whose geographic coordinates are the inverse rotation of that point.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .config import ALPHA_EULER_DEG, BETA_EULER_DEG, GAMMA_EULER_DEG, RAD


def rotation_matrix() -> np.ndarray:
    """The row-major flat 3×3 Euler matrix that maps geographic Cartesian coordinates to rotated ones, from
    (α, β, γ) = (50, 15, −90)° (FESOM2 ``set_mesh_transform_matrix``; ``fesom_mesh.c:105``). Uses the truncated-π
    ``RAD`` of :mod:`fesom_jax.config`, as the mesh export does."""
    al = ALPHA_EULER_DEG * RAD
    be = BETA_EULER_DEG * RAD
    ga = GAMMA_EULER_DEG * RAD
    ca, sa = math.cos(al), math.sin(al)
    cb, sb = math.cos(be), math.sin(be)
    cg, sg = math.cos(ga), math.sin(ga)
    return np.array([
        cg * ca - sg * cb * sa,
        cg * sa + sg * cb * ca,
        sg * sb,
        -sg * ca - cg * cb * sa,
        -sg * sa + cg * cb * ca,
        cg * sb,
        sb * sa,
        -sb * ca,
        cb,
    ], dtype=np.float64)


class Frame(NamedTuple):
    """The rotated frame at a set of points: the sines and cosines of each point's geographic latitude and longitude
    and of its rotated ones (radians), in the order of :func:`fesom_jax.jra55._g2r_trig`, and the Euler matrix
    (:func:`rotation_matrix`). A pytree: pass it into a jit as an argument, or cast it with
    :func:`fesom_jax.precision.cast_tree` for a single-precision run."""

    sin_lat: np.ndarray
    cos_lat: np.ndarray
    sin_lon: np.ndarray
    cos_lon: np.ndarray
    sin_rot_lat: np.ndarray
    cos_rot_lat: np.ndarray
    sin_rot_lon: np.ndarray
    cos_rot_lon: np.ndarray
    matrix: np.ndarray

    @classmethod
    def at(cls, lon, lat, rot_lon, rot_lat) -> Frame:
        """The frame at points given in both coordinate systems (radians, any shape)."""
        lon, lat, rot_lon, rot_lat = (np.asarray(values, np.float64) for values in (lon, lat, rot_lon, rot_lat))
        return cls(np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon),
                   np.sin(rot_lat), np.cos(rot_lat), np.sin(rot_lon), np.cos(rot_lon), rotation_matrix())

    @property
    def trig(self) -> tuple:
        """The eight tables as :func:`fesom_jax.jra55._g2r_trig` returns them."""
        return tuple(self)[:8]


def rotated_coordinates(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """The rotated longitude and latitude (radians) of points given by their geographic ones (FESOM2 ``g2r``)."""
    return _turn(rotation_matrix().reshape(3, 3), lon, lat)


def geographic_coordinates(rot_lon, rot_lat) -> tuple[np.ndarray, np.ndarray]:
    """The geographic longitude and latitude (radians) of points given by their rotated ones (FESOM2 ``r2g``, the
    transposed matrix)."""
    return _turn(rotation_matrix().reshape(3, 3).T, rot_lon, rot_lat)


def _turn(matrix: np.ndarray, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    lon, lat = np.asarray(lon, np.float64), np.asarray(lat, np.float64)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1) @ matrix.T
    return np.arctan2(xyz[..., 1], xyz[..., 0]), np.arcsin(np.clip(xyz[..., 2], -1.0, 1.0))


def node_frame(mesh) -> Frame:
    """The frame at the mesh's nodes, from their stored geographic and rotated coordinates (``geo_coord_nod2D``,
    ``coord_nod2D``): the tables the JRA55 reader uses to turn its wind."""
    geographic = np.asarray(mesh.geo_coord_nod2D, np.float64)
    rotated = np.asarray(mesh.coord_nod2D, np.float64)
    return Frame.at(geographic[:, 0], geographic[:, 1], rotated[:, 0], rotated[:, 1])


def element_frame(mesh) -> Frame:
    """The frame at the mesh's elements: each centroid in rotated coordinates (``elem_center_x``,
    ``elem_center_y``) and its geographic coordinates by the inverse rotation, as FESOM2 turns element vectors."""
    rot_lon = np.asarray(mesh.elem_center_x, np.float64)
    rot_lat = np.asarray(mesh.elem_center_y, np.float64)
    lon, lat = geographic_coordinates(rot_lon, rot_lat)
    return Frame.at(lon, lat, rot_lon, rot_lat)


def to_model_frame(east, north, frame: Frame, *, axis: int = -1):
    """Geographic (east, north) components at the frame's points turned into the model's rotated frame (FESOM2
    ``vector_g2r``). ``east`` and ``north`` hold the points on ``axis``; returns ``(u, v)`` of their shape."""
    sgl, cgl, sgo, cgo, srl, crl, sro, cro = _aligned(frame.trig, np.ndim(east), axis)
    m = frame.matrix
    txg = -north * sgl * cgo - east * sgo
    tyg = -north * sgl * sgo + east * cgo
    tzg = north * cgl
    txr = m[0] * txg + m[1] * tyg + m[2] * tzg
    tyr = m[3] * txg + m[4] * tyg + m[5] * tzg
    tzr = m[6] * txg + m[7] * tyg + m[8] * tzg
    v = -srl * cro * txr - srl * sro * tyr + crl * tzr
    u = -sro * txr + cro * tyr
    return u, v


def to_geographic(u, v, frame: Frame, *, axis: int = -1):
    """Components along the model's rotated frame at the frame's points turned east and north (FESOM2
    ``vector_r2g``, the transposed matrix). ``u`` and ``v`` hold the points on ``axis``; returns ``(east, north)``
    of their shape."""
    sgl, cgl, sgo, cgo, srl, crl, sro, cro = _aligned(frame.trig, np.ndim(u), axis)
    m = frame.matrix
    txg = -v * srl * cro - u * sro
    tyg = -v * srl * sro + u * cro
    tzg = v * crl
    txr = m[0] * txg + m[3] * tyg + m[6] * tzg
    tyr = m[1] * txg + m[4] * tyg + m[7] * tzg
    tzr = m[2] * txg + m[5] * tyg + m[8] * tzg
    north = -sgl * cgo * txr - sgl * sgo * tyr + cgl * tzr
    east = -sgo * txr + cgo * tyr
    return east, north


def _aligned(tables: tuple, ndim: int, axis: int) -> tuple:
    """The frame's [n] tables shaped to broadcast along ``axis`` of an ``ndim``-dimensional vector component (the
    tables themselves for the last axis)."""
    axis = axis % max(ndim, 1)
    if ndim <= 1 or axis == ndim - 1:
        return tables
    shape = [1] * ndim
    shape[axis] = -1
    return tuple(table.reshape(shape) for table in tables)
