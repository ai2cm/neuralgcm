"""Coordinates of an unstructured triangular ocean mesh, for coordax fields.

Scalars sit on the nodes (the triangles' vertices) and velocities on the
elements (the triangles); vertically, layer values sit on levels and values
between layers on interfaces. A model builds these from its own mesh.
"""

from __future__ import annotations

import dataclasses

import coordax as cx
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
ROTATED_UV_COMPONENTS = 'rotated_uv_component'


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True, eq=False)
class MeshNodes(cx.Coordinate):
  """The surface nodes of an unstructured mesh, at their geographic positions.

  Coordinates are static pytree nodes compared by value, hence the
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


def elements(count: int) -> cx.Coordinate:
  """The mesh's triangles."""
  return cx.SizedAxis(ELEMENTS, count)


def levels(count: int) -> cx.Coordinate:
  """The layers, surface first; `count` is the length of the model's arrays.

  A model may pad its arrays past the last layer, as FESOM pads nl - 1 to nl.
  """
  return cx.SizedAxis(LEVELS, count)


def interfaces(count: int) -> cx.Coordinate:
  """The boundaries between layers, from the surface down to the floor."""
  return cx.SizedAxis(INTERFACES, count)


def rotated_uv_components() -> cx.Coordinate:
  """The two components of a vector, in the mesh's own (possibly rotated) frame.

  They are not east and north when the mesh's poles are rotated, as FESOM's are.
  """
  return cx.SizedAxis(ROTATED_UV_COMPONENTS, 2)
