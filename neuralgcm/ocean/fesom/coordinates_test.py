"""The coordinates of fesom-jax's pi mesh."""

import functools

from absl.testing import absltest
from fesom_jax import mesh as fesom_mesh
from neuralgcm.ocean import coordinates as ocean_coordinates
from neuralgcm.ocean.fesom import coordinates
import numpy as np


@functools.cache
def pi_mesh() -> fesom_mesh.Mesh:
  """fesom-jax's pi mesh, the small global mesh it ships for tests."""
  return fesom_mesh.load_mesh()


class CoordinatesTest(absltest.TestCase):

  def test_axes_have_the_mesh_sizes(self):
    mesh = pi_mesh()
    self.assertEqual(coordinates.nodes(mesh).shape, (mesh.nod2D,))
    self.assertEqual(coordinates.levels(mesh).shape, (mesh.nl,))
    self.assertEqual(coordinates.interfaces(mesh).shape, (mesh.nl,))
    self.assertEqual(coordinates.elements(mesh).shape, (mesh.elem2D,))
    self.assertEqual(coordinates.rotated_uv_components().shape, (2,))

  def test_nodes_are_at_the_geographic_positions_in_degrees(self):
    mesh = pi_mesh()
    nodes = coordinates.nodes(mesh)
    self.assertEqual(nodes.dims, (ocean_coordinates.NODES,))
    # The mesh holds geographic (not rotated) positions in radians.
    radians = np.asarray(mesh.geo_coord_nod2D)
    np.testing.assert_allclose(np.deg2rad(nodes.longitude), radians[:, 0])
    np.testing.assert_allclose(np.deg2rad(nodes.latitude), radians[:, 1])
    self.assertLessEqual(np.max(np.abs(nodes.latitude)), 90.0)


if __name__ == '__main__':
  absltest.main()
