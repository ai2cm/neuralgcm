"""Coordinates of a FESOM mesh, for coordax fields of fesom-jax's arrays.

fesom-jax holds its fields on an unstructured triangular mesh: scalars such as
temperature and salinity at the triangles' vertices (the nodes), the velocity
at the triangles (the elements). In the vertical, layer quantities sit on the
levels and quantities between layers, such as the vertical velocity, on the
interfaces.
"""

from __future__ import annotations

import coordax as cx
from fesom_jax import mesh as fesom_mesh
from neuralgcm.ocean import coordinates
import numpy as np

LEVELS = 'fesom_level'
# the boundaries of the layers, as terrax pairs sigma with sigma_boundaries
INTERFACES = 'fesom_interface'
ELEMENTS = 'elem2'
# the u and v components of fesom-jax's vectors (the velocity and its
# tendencies), in the mesh's rotated frame
ROTATED_UV_COMPONENTS = 'rotated_uv_component'


def nodes(mesh: fesom_mesh.Mesh) -> coordinates.MeshNodes:
  """The mesh's surface nodes, at their geographic positions in degrees."""
  longitude, latitude = np.degrees(np.asarray(mesh.geo_coord_nod2D)).T
  return coordinates.MeshNodes(longitude, latitude)


def levels(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The mesh's layers, on which fesom-jax holds tracers and velocities.

  The mesh has nl - 1 layers, which fesom-jax's physics state pads to nl
  entries, the last unused, so that layer and interface arrays share a shape.
  (Its biogeochemistry arrays are not padded, and are not on this axis.)

  Args:
    mesh: the mesh.

  Returns:
    The nl-entry axis.
  """
  return cx.SizedAxis(LEVELS, mesh.nl)


def interfaces(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The mesh's layer interfaces, the surface first and the deepest floor last.

  fesom-jax holds the vertical velocity, the buoyancy frequency, the vertical
  diffusivity and viscosity and TKE at the nl interfaces of its nl - 1 layers.

  Args:
    mesh: the mesh.

  Returns:
    The nl-entry axis.
  """
  return cx.SizedAxis(INTERFACES, mesh.nl)


def elements(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The mesh's triangles."""
  return cx.SizedAxis(ELEMENTS, mesh.elem2D)


def rotated_uv_components() -> cx.Coordinate:
  """The u and v on which fesom-jax stacks its velocities and tendencies.

  fesom-jax holds a vector's two components on the last axis of one array
  (`uv`, `uvnode` and their tendencies), in the mesh's rotated frame: they are
  not east and north.

  Returns:
    The two-entry axis.
  """
  return cx.SizedAxis(ROTATED_UV_COMPONENTS, 2)
