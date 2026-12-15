"""The coordinates of a fesom-jax mesh, as `neuralgcm.ocean.coordinates`.

fesom-jax's arrays put scalars on the mesh's nodes and velocities on its
elements, both by layer. It pads its nl - 1 layers to nl entries, so that a
layer array and an interface array are both nl long.
"""

from __future__ import annotations

import coordax as cx
from fesom_jax import mesh as fesom_mesh
from neuralgcm.ocean import coordinates
import numpy as np


def nodes(mesh: fesom_mesh.Mesh) -> coordinates.MeshNodes:
  """The mesh's nodes, at their geographic positions.

  fesom-jax holds each node's position twice: geographic (`geo_coord_nod2D`)
  and in its rotated frame (`coord_nod2D`), both in radians. The nodes are
  where they are on the Earth, so the geographic ones, in degrees.

  Args:
    mesh: the mesh.

  Returns:
    The nodes.
  """
  longitude, latitude = np.degrees(np.asarray(mesh.geo_coord_nod2D)).T
  return coordinates.MeshNodes(longitude, latitude)


def elements(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The mesh's triangles."""
  return coordinates.elements(mesh.elem2D)


def levels(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The mesh's layers, padded to nl entries as fesom-jax pads them."""
  return coordinates.levels(mesh.nl)


def interfaces(mesh: fesom_mesh.Mesh) -> cx.Coordinate:
  """The nl boundaries of the mesh's nl - 1 layers, surface first."""
  return coordinates.interfaces(mesh.nl)
