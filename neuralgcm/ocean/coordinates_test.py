"""The coordinates of an unstructured ocean mesh."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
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


class AxesTest(absltest.TestCase):

  def test_axes_have_the_ocean_dimensions_and_the_given_sizes(self):
    for axis, name, size in [
        (coordinates.elements(7), coordinates.ELEMENTS, 7),
        (coordinates.levels(4), coordinates.LEVELS, 4),
        (coordinates.interfaces(5), coordinates.INTERFACES, 5),
        (
            coordinates.rotated_uv_components(),
            coordinates.ROTATED_UV_COMPONENTS,
            2,
        ),
    ]:
      with self.subTest(name):
        self.assertEqual(axis.dims, (name,))
        self.assertEqual(axis.shape, (size,))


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

  def test_nodes_are_not_equal_to_another_coordinate_of_their_size(self):
    nodes = some_nodes(size=5)
    self.assertNotEqual(nodes, cx.SizedAxis(coordinates.NODES, 5))

  def test_nodes_accept_positions_as_lists(self):
    nodes = some_nodes()
    from_lists = coordinates.MeshNodes(
        nodes.longitude.tolist(), nodes.latitude.tolist()
    )
    self.assertEqual(from_lists, nodes)
    self.assertEqual(hash(from_lists), hash(nodes))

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

  def test_nodes_survive_a_dataset_shared_with_a_longitude_latitude_grid(self):
    # An atmosphere's grid names its dimensions longitude and latitude, which
    # must not replace the nodes' positions when both are in one dataset.
    nodes = some_nodes()
    values = np.arange(nodes.shape[0], dtype=np.float32)
    ocean = cx.field(values, nodes).to_xarray().rename('ocean')
    grid = cx.coords.compose(
        cx.LabeledAxis('longitude', np.linspace(0.0, 270.0, 4)),
        cx.LabeledAxis('latitude', np.linspace(-45.0, 45.0, 3)),
    )
    atmosphere = cx.field(np.zeros(grid.shape), grid).to_xarray()
    dataset = xarray.merge([atmosphere.rename('atmosphere'), ocean])
    read = cx.from_xarray(
        dataset['ocean'], coord_types=(coordinates.MeshNodes, cx.DummyAxis)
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
        coords={
            coordinates.NODE_LONGITUDE: ('x', positions),
            coordinates.NODE_LATITUDE: ('x', positions),
        },
    )
    with self.assertRaisesRegex(
        ValueError, f'dimension .x. != .{coordinates.NODES}.'
    ):
      cx.from_xarray(data, coord_types=(coordinates.MeshNodes,))


if __name__ == '__main__':
  absltest.main()
