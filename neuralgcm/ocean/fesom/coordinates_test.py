"""The coordinates of a fesom-jax mesh, on fesom-jax's pi mesh."""

from absl.testing import absltest
from fesom_jax import mesh as fesom_mesh
from fesom_jax import rotation
import jax
from neuralgcm.ocean import coordinates
from neuralgcm.ocean.fesom import coordinates as fesom_coordinates
import numpy as np


def _pi_mesh() -> fesom_mesh.Mesh:
  """fesom-jax's pi mesh, in double precision, as fesom-jax loads it."""
  with jax.enable_x64(True):
    return fesom_mesh.load_mesh()


class MeshCoordinatesTest(absltest.TestCase):

  def test_nodes_are_at_their_geographic_positions_in_degrees(self):
    mesh = _pi_mesh()
    nodes = fesom_coordinates.nodes(mesh)
    self.assertEqual(nodes.shape, (mesh.nod2D,))
    # fesom-jax's rotation takes the rotated positions back to the geographic
    rotated = np.asarray(mesh.coord_nod2D)
    longitude, latitude = rotation.geographic_coordinates(
        rotated[:, 0], rotated[:, 1]
    )
    np.testing.assert_allclose(np.deg2rad(nodes.latitude), latitude, atol=1e-9)
    # longitudes agree around the circle, whichever turn each is given in
    turns = np.deg2rad(nodes.longitude) - longitude
    np.testing.assert_allclose(np.sin(turns), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.cos(turns), 1.0, atol=1e-9)

  def test_axes_have_the_meshs_sizes(self):
    mesh = _pi_mesh()
    for axis, name, size in (
        (fesom_coordinates.elements(mesh), coordinates.ELEMENTS, mesh.elem2D),
        (fesom_coordinates.levels(mesh), coordinates.LEVELS, mesh.nl),
        (fesom_coordinates.interfaces(mesh), coordinates.INTERFACES, mesh.nl),
    ):
      with self.subTest(name):
        self.assertEqual(axis.dims, (name,))
        self.assertEqual(axis.shape, (size,))


if __name__ == '__main__':
  absltest.main()
