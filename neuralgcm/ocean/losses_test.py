"""The wet-area loss, on the light stepper's small mesh with dry cells."""

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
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
# float32 sums of a few dozen order-one products: a few dozen ulps.
RTOL = 64 * np.finfo(np.float32).eps
# A weight a config could hold by mistake, typed so that it reaches the check.
_A_STRING: Any = '1.0'


def _area_mean(values, areas) -> float:
  """The mean of `values` over cells of `areas`, weighted by them."""
  return float(np.sum(values * areas) / np.sum(areas))


def _surface(stepper) -> cx.Field:
  return cx.field(np.zeros(6), stepper.nodes)


def _with_a_dry_middle_level(areas: stepper_lib.WetAreas):
  """`areas` with the second level dry everywhere, and the third not."""
  nodes = np.asarray(areas.nodes.data).copy()
  nodes[:, 1] = 0.0
  return stepper_lib.WetAreas(
      cx.field(nodes, cx.get_coordinate(areas.nodes)), areas.elements
  )


class MseLossTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # the third level holds water at two nodes, so it has a weight
      ('third_level_partly_wet', testing.NODE_WET_LEVELS, (100.0, 50.0, 10.0)),
      # it holds none, so a config gives weights for two levels alone
      ('third_level_dry', np.full(6, 2), (100.0, 50.0)),
  )
  def test_is_the_wet_area_mean_of_each_weighted_squared_error(
      self, node_wet_levels, salinity_weights
  ):
    stepper = testing.dry_cell_stepper(node_wet_levels=node_wet_levels)
    forecast, target, errors = testing.forecast_with_errors(stepper)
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
    nodes = testing.column_areas(testing.NODE_AREAS, node_wet_levels)
    elements = testing.column_areas(
        testing.ELEMENT_AREAS, testing.ELEMENT_WET_LEVELS
    )
    # a level with no water weighs nothing, whatever its weight
    by_level = np.zeros(3)
    by_level[: len(salinity_weights)] = salinity_weights
    expected = (
        2.0 * _area_mean(errors['temperature'] ** 2, nodes)
        + _area_mean(by_level * errors['salinity'] ** 2, nodes)
        + 4.0 * _area_mean(errors['u_velocity'] ** 2, elements)
        # the surface takes the top level's areas, where every column is wet
        + 0.5
        * _area_mean(errors['sea_surface_height'] ** 2, testing.NODE_AREAS)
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
    stepper = testing.dry_cell_stepper()
    other = testing.dry_cell_stepper(node_areas=testing.NODE_AREAS[::-1])
    forecast, target, _ = testing.forecast_with_errors(stepper)
    names = ('temperature', 'salinity')
    forecast = {name: forecast[name] for name in names}
    target = {name: target[name] for name in names}
    traces = []

    @jax.jit
    def total(evaluator):
      traces.append(None)
      return evaluator.evaluate_total(forecast, target).data

    totals = []
    # equal areas in objects of their own, as each build of a loss reads them
    for one in (stepper, testing.dry_cell_stepper(), other):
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


# What the loss's pieces refuse, each a function of the small mesh's stepper.
_REFUSALS: dict[str, Callable[[testing.LightStepper], object]] = {
    # areas off the columns, or not areas
    'negative_areas': lambda s: stepper_lib.WetAreas(
        cx.field(-np.ones((6, 3)), s.input_coordinates['temperature']),
        s.wet_areas.elements,
    ),
    'infinite_areas': lambda s: stepper_lib.WetAreas(
        cx.field(np.full((6, 3), np.inf), s.input_coordinates['temperature']),
        s.wet_areas.elements,
    ),
    'areas_of_the_surface_alone': lambda s: stepper_lib.WetAreas(
        cx.field(np.ones(6), s.nodes), s.wet_areas.elements
    ),
    # a layout or level the weighting has no weights for
    'weights_on_interfaces': lambda s: losses.WetAreaWeighting(
        s.wet_areas
    ).weights(
        cx.field(np.zeros((6, 4)), s.nodes, coordinates.interfaces(4)), 'w'
    ),
    'weights_of_the_surface_on_a_level': lambda s: losses.WetAreaWeighting(
        s.wet_areas, level=0
    ).weights(_surface(s), 'sea_surface_height'),
    'a_level_it_lacks': lambda s: losses.WetAreaWeighting(s.wet_areas, level=3),
    'a_bool_level': lambda s: losses.WetAreaWeighting(s.wet_areas, level=True),
    'a_level_without_water': lambda s: losses.WetAreaWeighting(
        testing.dry_cell_stepper(node_wet_levels=np.full(6, 2)).wet_areas,
        level=2,
    ),
    # weights that are not one positive number, or one per wet level
    'a_zero_weight': lambda s: losses.per_variable_scaler(
        {'salinity': 0.0}, s.wet_areas
    ),
    'a_negative_weight': lambda s: losses.per_variable_scaler(
        {'salinity': -1.0}, s.wet_areas
    ),
    'a_weight_not_finite': lambda s: losses.per_variable_scaler(
        {'salinity': np.nan}, s.wet_areas
    ),
    'a_bool_weight': lambda s: losses.per_variable_scaler(
        {'salinity': True}, s.wet_areas
    ),
    'a_string_weight': lambda s: losses.per_variable_scaler(
        {'salinity': _A_STRING}, s.wet_areas
    ),
    'no_weights_per_level': lambda s: losses.per_variable_scaler(
        {'salinity': ()}, s.wet_areas
    ),
    'too_few_weights_per_level': lambda s: losses.per_variable_scaler(
        {'salinity': (1.0, 2.0)}, s.wet_areas
    ),
    'a_negative_weight_on_a_level': lambda s: losses.per_variable_scaler(
        {'salinity': (1.0, -2.0, 3.0)}, s.wet_areas
    ),
    # one weight for each of the two levels that hold water, the top and the
    # third, so that only the gap between them is refused
    'water_below_a_level_with_none': lambda s: losses.per_variable_scaler(
        {'salinity': (1.0, 2.0)}, _with_a_dry_middle_level(s.wet_areas)
    ),
    'weights_per_level_off_the_levels': lambda s: losses.per_variable_scaler(
        {'sea_surface_height': (1.0, 2.0, 3.0)}, s.wet_areas
    ).scales(_surface(s), 'sea_surface_height'),
}


class RefusalTest(parameterized.TestCase):

  @parameterized.named_parameters(_REFUSALS.items())
  def test_refuses(self, refuse):
    with self.assertRaises(ValueError):
      refuse(testing.dry_cell_stepper())


if __name__ == '__main__':
  absltest.main()
