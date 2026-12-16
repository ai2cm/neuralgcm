"""The wet-area loss, on the light stepper's small mesh with dry cells."""

from typing import Any

from absl.testing import absltest
import coordax as cx
import jax
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import losses
from neuralgcm.ocean import stepper as stepper_lib
from neuralgcm.ocean import testing
import numpy as np
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators

KEY = testing.OCEAN_KEY
# Each node column's area (m^2) and the levels it holds water on, from the
# top, of three; the third level holds water at two nodes only.
NODE_AREAS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
NODE_WET_LEVELS = np.array([3, 3, 2, 1, 2, 1])
# Each element column's, of the eight triangles.
ELEMENT_AREAS = np.array([2.0, 1.0, 4.0, 3.0, 1.0, 2.0, 5.0, 1.0])
ELEMENT_WET_LEVELS = np.array([2, 3, 1, 2, 2, 1, 3, 1])
# float32 sums of a few dozen order-one products: a few dozen ulps.
RTOL = 64 * np.finfo(np.float32).eps


def _areas(areas, wet_levels, levels: int = 3) -> np.ndarray:
  """Each column's area on the levels it holds water on, zero below."""
  wet = np.arange(levels)[None, :] < wet_levels[:, None]
  return np.where(wet, areas[:, None], 0.0)


def _stepper(
    node_areas: np.ndarray | None = None,
) -> testing.LightStepper:
  """The light stepper's small mesh, with the dry cells above."""
  plain = testing.light_stepper()
  node_volume = plain.input_coordinates['temperature']
  element_volume = plain.input_coordinates['u_velocity']
  if node_areas is None:
    node_areas = _areas(NODE_AREAS, NODE_WET_LEVELS)
  return testing.LightStepper(
      plain.nodes,
      elements=element_volume.shape[0],
      levels=node_volume.shape[1],
      wet_areas=stepper_lib.WetAreas(
          cx.field(node_areas, node_volume),
          cx.field(_areas(ELEMENT_AREAS, ELEMENT_WET_LEVELS), element_volume),
      ),
  )


def _forecast_and_target(stepper):
  """A target, and a forecast whose error differs in every cell.

  The error on dry cells is huge, so that weighing them at all shows.
  """
  rng = np.random.default_rng(0)
  areas = stepper.wet_areas
  wet = {
      coordinates.NODES: np.asarray(areas.nodes.data) > 0,
      coordinates.ELEMENTS: np.asarray(areas.elements.data) > 0,
  }
  forecast, target, errors = {}, {}, {}
  for name, coordinate in stepper.input_coordinates.items():
    values = rng.normal(size=coordinate.shape)
    error = rng.uniform(0.5, 2.0, size=coordinate.shape)
    if coordinates.LEVELS in coordinate.dims:
      error = np.where(wet[coordinate.dims[0]], error, 1e6)
    errors[name] = error
    target[name] = cx.field(values.astype(np.float32), coordinate)
    forecast[name] = cx.field((values + error).astype(np.float32), coordinate)
  return forecast, target, errors


def _area_mean(values, areas) -> float:
  """The mean of `values` over cells of `areas`, weighted by them."""
  return float(np.sum(values * areas) / np.sum(areas))


class MseLossTest(absltest.TestCase):

  def test_is_the_wet_area_mean_of_each_weighted_squared_error(self):
    stepper = _stepper()
    forecast, target, errors = _forecast_and_target(stepper)
    salinity_weights = (100.0, 50.0, 10.0)
    loss = losses.mse_loss(
        stepper,
        {
            'temperature': 2.0,
            'salinity': salinity_weights,
            'u_velocity': 4.0,
            'sea_surface_height': 0.5,
        },
        data_key=KEY,
    )
    nodes = _areas(NODE_AREAS, NODE_WET_LEVELS)
    elements = _areas(ELEMENT_AREAS, ELEMENT_WET_LEVELS)
    by_level = np.asarray(salinity_weights)[None, :]
    expected = (
        2.0 * _area_mean(errors['temperature'] ** 2, nodes)
        + _area_mean(by_level * errors['salinity'] ** 2, nodes)
        + 4.0 * _area_mean(errors['u_velocity'] ** 2, elements)
        # the surface takes the top level's areas, where every column is wet
        + 0.5 * _area_mean(errors['sea_surface_height'] ** 2, NODE_AREAS)
    )
    # v_velocity, which has no weight, is not scored, its error and all
    total = loss.evaluate_total({KEY: forecast}, {KEY: target})
    np.testing.assert_allclose(np.asarray(total.data), expected, rtol=RTOL)

  def test_a_jitted_function_shares_a_program_only_between_equal_weights(
      self,
  ):
    # terrax's aggregators are pytree metadata, which jax compares to decide
    # whether a jitted function given one can reuse its program; terrax's
    # SelectKeys compares by identity, so these evaluators select nothing
    stepper = _stepper()
    other = _stepper(node_areas=_areas(NODE_AREAS[::-1], NODE_WET_LEVELS))
    forecast, target, _ = _forecast_and_target(stepper)
    names = ('temperature', 'salinity')
    forecast = {name: forecast[name] for name in names}
    target = {name: target[name] for name in names}
    traces = []

    @jax.jit
    def total(evaluator):
      traces.append(None)
      return evaluator.evaluate_total(forecast, target).data

    totals = []
    for one in (stepper, stepper, other):
      areas = one.wet_areas
      evaluator = evaluators.Evaluator(
          metrics={'mse': deterministic_losses.MSE()},
          aggregators=aggregation.Aggregator(
              dims_to_reduce=losses.DIMS_TO_REDUCE,
              weight_by=[losses.WetAreaWeighting(areas)],
              scale_by=[
                  losses.per_variable_scaler(
                      {'temperature': 1.0, 'salinity': (1.0, 2.0, 3.0)}, areas
                  )
              ],
          ),
      )
      totals.append(np.asarray(total(evaluator)))
      np.testing.assert_allclose(
          totals[-1],
          np.asarray(evaluator.evaluate_total(forecast, target).data),
          rtol=RTOL,
      )
    self.assertLen(traces, 2)
    self.assertNotAlmostEqual(float(totals[0]), float(totals[2]), places=3)


class WetAreaWeightingTest(absltest.TestCase):

  def test_weighs_each_layout_by_its_cells_share_of_the_wet_area(self):
    stepper = _stepper()
    weighting = losses.WetAreaWeighting(stepper.wet_areas)
    nodes = _areas(NODE_AREAS, NODE_WET_LEVELS)
    elements = _areas(ELEMENT_AREAS, ELEMENT_WET_LEVELS)
    coordinates_of = stepper.input_coordinates
    for name, areas in (
        ('temperature', nodes),
        ('u_velocity', elements),
        ('sea_surface_height', NODE_AREAS),
    ):
      with self.subTest(name):
        field = cx.field(np.zeros(areas.shape), coordinates_of[name])
        np.testing.assert_allclose(
            np.asarray(weighting.weights(field, name).data),
            areas / areas.sum(),
            rtol=np.finfo(np.float32).eps,
        )

  def test_weighs_only_the_cells_of_its_level(self):
    stepper = _stepper()
    weighting = losses.WetAreaWeighting(stepper.wet_areas, level=2)
    # the third level holds water at the first two nodes alone
    expected = np.zeros((6, 3))
    expected[:2, 2] = NODE_AREAS[:2] / NODE_AREAS[:2].sum()
    field = cx.field(
        np.zeros((6, 3)), stepper.input_coordinates['temperature']
    )
    np.testing.assert_allclose(
        np.asarray(weighting.weights(field, 'temperature').data),
        expected,
        rtol=np.finfo(np.float32).eps,
    )

  def test_refuses_what_it_has_no_weights_for(self):
    stepper = _stepper()
    areas = stepper.wet_areas
    surface = cx.field(np.zeros(6), stepper.nodes)
    interfaces = cx.field(
        np.zeros((6, 4)), stepper.nodes, coordinates.interfaces(4)
    )
    dry_level = _stepper(node_areas=_areas(NODE_AREAS, np.full(6, 2)))
    for name, refuse in (
        ('interfaces', lambda: losses.WetAreaWeighting(areas).weights(
            interfaces, 'w'
        )),
        ('surface_on_a_level', lambda: losses.WetAreaWeighting(
            areas, level=0
        ).weights(surface, 'sea_surface_height')),
        ('a_level_it_lacks', lambda: losses.WetAreaWeighting(areas, level=3)),
        ('a_bool_level', lambda: losses.WetAreaWeighting(areas, level=True)),
        ('a_level_without_water', lambda: losses.WetAreaWeighting(
            dry_level.wet_areas, level=2
        )),
    ):
      with self.subTest(name), self.assertRaises(ValueError):
        refuse()


class PerVariableScalerTest(absltest.TestCase):

  def test_scales_the_dry_levels_below_the_wet_ones_by_zero(self):
    # no column holds water on the third level
    stepper = _stepper(node_areas=_areas(NODE_AREAS, np.full(6, 2)))
    self.assertEqual(losses.wet_levels(stepper.wet_areas), 2)
    scaler = losses.per_variable_scaler(
        {'salinity': (3.0, 5.0)}, stepper.wet_areas
    )
    field = cx.field(np.zeros((6, 3)), stepper.input_coordinates['salinity'])
    salinity = scaler.scalers_by_name['salinity']
    np.testing.assert_array_equal(
        np.asarray(salinity.scales(field, 'salinity').data), [3.0, 5.0, 0.0]
    )

  def test_refuses_weights_that_are_not_one_or_one_per_wet_level(self):
    areas = _stepper().wet_areas
    cases: tuple[tuple[str, Any], ...] = (
        ('zero', 0.0),
        ('negative', -1.0),
        ('not_finite', np.nan),
        ('a_bool', True),
        ('a_string', '1.0'),
        ('too_few_levels', (1.0, 2.0)),
        ('a_negative_level', (1.0, -2.0, 3.0)),
        ('none', ()),
    )
    for name, weight in cases:
      with self.subTest(name), self.assertRaises(ValueError):
        losses.per_variable_scaler({'salinity': weight}, areas)

  def test_refuses_weights_per_level_for_a_field_off_the_levels(self):
    stepper = _stepper()
    scaler = losses.per_variable_scaler(
        {'sea_surface_height': (1.0, 2.0, 3.0)}, stepper.wet_areas
    )
    with self.assertRaises(ValueError):
      scaler.scales(cx.field(np.zeros(6), stepper.nodes), 'sea_surface_height')


class WetAreasTest(absltest.TestCase):

  def test_compares_and_hashes_by_value(self):
    one, same = _stepper().wet_areas, _stepper().wet_areas
    other = _stepper(_areas(NODE_AREAS[::-1], NODE_WET_LEVELS)).wet_areas
    self.assertEqual(one, same)
    self.assertEqual(hash(one), hash(same))
    self.assertNotEqual(one, other)
    # and so do the weightings and scalers of them, as jax compares them
    self.assertEqual(
        losses.WetAreaWeighting(one, level=1),
        losses.WetAreaWeighting(same, level=1),
    )
    self.assertNotEqual(
        losses.WetAreaWeighting(one), losses.WetAreaWeighting(one, level=1)
    )
    self.assertEqual(
        losses.per_variable_scaler({'salinity': (1.0, 2.0, 3.0)}, one),
        losses.per_variable_scaler({'salinity': (1.0, 2.0, 3.0)}, same),
    )

  def test_refuses_areas_that_are_negative_or_off_the_columns(self):
    stepper = _stepper()
    node_volume = stepper.input_coordinates['temperature']
    elements = stepper.wet_areas.elements
    for name, nodes in (
        ('negative', cx.field(-np.ones((6, 3)), node_volume)),
        ('not_finite', cx.field(np.full((6, 3), np.inf), node_volume)),
        ('surface_only', cx.field(np.ones(6), stepper.nodes)),
    ):
      with self.subTest(name), self.assertRaises(ValueError):
        stepper_lib.WetAreas(nodes, elements)


if __name__ == '__main__':
  absltest.main()
