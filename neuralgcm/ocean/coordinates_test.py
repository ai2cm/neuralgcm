"""The coordinates of an unstructured mesh, and of fesom-jax's pi mesh."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from fesom_jax import mesh as fesom_mesh
import jax
import jax.numpy as jnp
from neuralgcm.ocean import coordinates
import numpy as np
import xarray


def some_nodes(size: int = 5) -> coordinates.MeshNodes:
  """Nodes spread over the globe, at distinct positions."""
  return coordinates.MeshNodes(
      np.linspace(0.0, 288.0, size), np.linspace(-80.0, 80.0, size)
  )


@functools.cache
def pi_mesh() -> fesom_mesh.Mesh:
  """fesom-jax's pi mesh, the small global mesh it ships for tests."""
  return fesom_mesh.load_mesh()


class FesomMeshTest(absltest.TestCase):

  def test_axes_have_the_mesh_sizes(self):
    mesh = pi_mesh()
    self.assertEqual(coordinates.MeshNodes.from_mesh(mesh).shape, (mesh.nod2D,))
    self.assertEqual(coordinates.levels(mesh).shape, (mesh.nl,))
    self.assertEqual(coordinates.interfaces(mesh).shape, (mesh.nl,))
    self.assertEqual(coordinates.elements(mesh).shape, (mesh.elem2D,))
    self.assertEqual(coordinates.rotated_uv_components().shape, (2,))

  def test_nodes_are_at_the_geographic_positions_in_degrees(self):
    mesh = pi_mesh()
    nodes = coordinates.MeshNodes.from_mesh(mesh)
    # The mesh holds geographic (not rotated) positions in radians.
    radians = np.asarray(mesh.geo_coord_nod2D)
    np.testing.assert_allclose(np.deg2rad(nodes.longitude), radians[:, 0])
    np.testing.assert_allclose(np.deg2rad(nodes.latitude), radians[:, 1])
    self.assertLessEqual(np.max(np.abs(nodes.latitude)), 90.0)


class MeshNodesTest(parameterized.TestCase):

  def test_nodes_have_one_dimension_of_one_entry_per_node(self):
    nodes = some_nodes(size=5)
    self.assertEqual(nodes.dims, (coordinates.NODES,))
    self.assertEqual(nodes.shape, (5,))

  def test_nodes_compare_by_value(self):
    nodes = some_nodes()
    again = some_nodes()
    self.assertIsNot(again.longitude, nodes.longitude)
    self.assertEqual(again, nodes)
    self.assertEqual(hash(again), hash(nodes))
    self.assertNotEqual(
        coordinates.MeshNodes(nodes.longitude + 1e-6, nodes.latitude), nodes
    )
    self.assertNotEqual(
        coordinates.MeshNodes(nodes.longitude, nodes.latitude + 1e-6), nodes
    )

  @parameterized.named_parameters(
      dict(testcase_name='lengths_differ', lon_shape=(4,), lat_shape=(5,)),
      dict(testcase_name='two_dimensional', lon_shape=(4, 2), lat_shape=(4, 2)),
  )
  def test_nodes_refuse_positions_not_one_per_node(self, lon_shape, lat_shape):
    with self.assertRaisesRegex(
        ValueError, 'one-dimensional and of one length'
    ):
      coordinates.MeshNodes(np.zeros(lon_shape), np.zeros(lat_shape))

  def test_nodes_pass_through_jit(self):
    # A module holding the nodes passes them to jit as part of a pytree, which
    # must keep the nodes static rather than trace their positions.
    nodes = some_nodes()
    values = jnp.arange(nodes.shape[0], dtype=jnp.float32)
    doubled = jax.jit(lambda coord, x: cx.field(x * 2, coord))(nodes, values)
    self.assertEqual(cx.get_coordinate(doubled), nodes)
    np.testing.assert_array_equal(doubled.data, values * 2)

  def test_field_on_nodes_survives_xarray(self):
    nodes = some_nodes()
    values = jnp.arange(nodes.shape[0], dtype=jnp.float32)
    read = cx.from_xarray(
        cx.field(values, nodes).to_xarray(),
        coord_types=(coordinates.MeshNodes, cx.DummyAxis),
    )
    self.assertEqual(cx.get_coordinate(read), nodes)
    np.testing.assert_array_equal(read.data, values)

  def test_xarray_without_node_positions_is_not_read_as_nodes(self):
    data = xarray.DataArray(np.zeros(4), dims=(coordinates.NODES,))
    read = cx.from_xarray(
        data, coord_types=(coordinates.MeshNodes, cx.DummyAxis)
    )
    self.assertNotIsInstance(cx.get_coordinate(read), coordinates.MeshNodes)

  def test_xarray_on_another_dimension_is_not_read_as_nodes(self):
    # Positions alone do not make a dimension the mesh's nodes: reading it as
    # nodes would rename it.
    positions = np.zeros(4)
    data = xarray.DataArray(
        positions,
        dims=('x',),
        coords={'longitude': ('x', positions), 'latitude': ('x', positions)},
    )
    with self.assertRaisesRegex(
        ValueError, f'dimension .x. != .{coordinates.NODES}.'
    ):
      cx.from_xarray(data, coord_types=(coordinates.MeshNodes,))


if __name__ == '__main__':
  absltest.main()
