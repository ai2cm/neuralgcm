"""Coordinates of an unstructured ocean mesh, for coordax fields.

An unstructured mesh, such as the triangles fesom-jax runs on, has no
longitude-latitude grid. Scalars such as temperature and salinity are at the
triangles' vertices (the nodes), each at its own position, and the velocity at
the triangles (the elements). In the vertical, layer quantities sit on the
levels and quantities between layers, such as the vertical velocity, on the
interfaces. The axes are built from a fesom-jax mesh, but the nodes' positions
apply to any data on the same nodes.
"""

from __future__ import annotations

import dataclasses

import coordax as cx
from fesom_jax import mesh as fesom_mesh
import jax
import numpy as np
import xarray

# Dimension names. The vertical ones say they are the ocean's, so that they do
# not clash with an atmosphere's levels in a coupled model or its data.
NODES = 'node'
ELEMENTS = 'element'
LEVELS = 'ocean_level'
# the boundaries of the layers, as terrax pairs sigma with sigma_boundaries
INTERFACES = 'ocean_interface'
# the u and v components of fesom-jax's vectors (the velocity and its
# tendencies), in the mesh's rotated frame
ROTATED_UV_COMPONENTS = 'rotated_uv_component'


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True, eq=False)
class MeshNodes(cx.Coordinate):
  """The surface nodes of an unstructured mesh, such as FESOM's.

  One dimension, `node`, carrying each node's longitude and latitude in
  degrees. Coordinates are static pytree nodes compared by value, hence the
  ArrayKey-based `__eq__` and `__hash__` (coordax.LabeledAxis's recipe).

  Attributes:
    longitude: [nodes] degrees east.
    latitude: [nodes] degrees north.
  """

  longitude: np.ndarray
  latitude: np.ndarray

  def __post_init__(self):
    if np.ndim(self.longitude) != 1 or np.shape(self.longitude) != np.shape(
        self.latitude
    ):
      raise ValueError(
          'longitude and latitude must be one-dimensional and of one length,'
          f' not of shapes {np.shape(self.longitude)} and'
          f' {np.shape(self.latitude)}'
      )

  @classmethod
  def from_mesh(cls, mesh: fesom_mesh.Mesh) -> MeshNodes:
    """The nodes of a fesom-jax mesh, at their geographic coordinates."""
    longitude, latitude = np.degrees(np.asarray(mesh.geo_coord_nod2D)).T
    return cls(longitude, latitude)

  @property
  def dims(self) -> tuple[str, ...]:
    return (NODES,)

  @property
  def shape(self) -> tuple[int, ...]:
    return self.longitude.shape

  @property
  def fields(self) -> dict[str, cx.Field]:
    return {
        'longitude': cx.field(self.longitude, self),
        'latitude': cx.field(self.latitude, self),
    }

  def _components(self):
    return (
        cx.coords.ArrayKey(self.longitude),
        cx.coords.ArrayKey(self.latitude),
    )

  def __eq__(self, other):
    # Equality must accept any object, as for coordax.LabeledAxis.
    return (
        isinstance(other, MeshNodes)
        and self._components() == other._components()
    )

  def __hash__(self):
    return hash(self._components())

  @classmethod
  def from_xarray(
      cls, dims: tuple[str, ...], coords: xarray.Coordinates
  ) -> MeshNodes | cx.coords.NoCoordinateMatch:
    """The nodes from xarray's dimensions and coordinates (coordax's hook)."""
    if dims[0] != NODES:
      return cx.coords.NoCoordinateMatch(f'dimension {dims[0]!r} != {NODES!r}')
    if 'longitude' not in coords or 'latitude' not in coords:
      return cx.coords.NoCoordinateMatch(
          f'{NODES} has no longitude/latitude coordinates'
      )
    return cls(
        np.asarray(coords['longitude'].data),
        np.asarray(coords['latitude'].data),
    )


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
