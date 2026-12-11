"""Coordinates of an unstructured ocean mesh, for coordax fields.

An unstructured mesh, such as FESOM's triangles, has no longitude-latitude grid:
its surface points are a list, each at its own position. `MeshNodes` is that
list as a coordax coordinate. What builds it from a particular model's mesh
lives with that model, as in `neuralgcm.ocean.fesom.coordinates`.
"""

from __future__ import annotations

import dataclasses

import coordax as cx
import jax
import numpy as np
import xarray

NODES = 'nod2'  # as FESOM names its surface nodes


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True, eq=False)
class MeshNodes(cx.Coordinate):
  """The surface nodes of an unstructured mesh.

  One dimension, `nod2`, carrying each node's longitude and latitude in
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
