"""The loss on an unstructured mesh, on the light stepper's small mesh."""

from collections.abc import Callable
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import losses
from neuralgcm.ocean import testing
import numpy as np
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators

KEY = testing.OCEAN_KEY
# float32 sums of a few dozen products: a few dozen ulps.
RTOL = 64 * np.finfo(np.float32).eps
# A weight a config could hold by mistake, typed so that it reaches the check.
_A_STRING: Any = '1.0'


def _mean(values, weights) -> float:
  """The mean of `values` over cells, weighted by `weights`."""
  return float(np.sum(values * weights) / np.sum(weights))


def _ocean(wet_levels, levels: int = 3) -> np.ndarray:
  """Each column's cells down to its wet levels."""
  return np.arange(levels)[None, :] < np.asarray(wet_levels)[:, None]


class UnstructuredMeshMseTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # the third level holds ocean at two nodes, so it has a weight
      ('third_level_partly_wet', testing.NODE_WET_LEVELS, (100.0, 50.0, 10.0)),
      # it holds none, so a config gives weights for two levels alone
      ('third_level_dry', np.full(6, 2), (100.0, 50.0)),
  )
  def test_is_the_ocean_area_mean_of_each_weighted_squared_error(
      self, node_wet_levels, salinity_weights
  ):
    stepper = testing.dry_cell_stepper(node_wet_levels=node_wet_levels)
    forecast, target, errors = testing.forecast_with_errors(stepper)
    loss = losses.unstructured_mesh_mse(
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
    # a level with no ocean weighs nothing, whatever its weight
    by_level = np.zeros(3)
    by_level[: len(salinity_weights)] = salinity_weights
    expected = (
        2.0 * _mean(errors['temperature'] ** 2, nodes)
        + _mean(by_level * errors['salinity'] ** 2, nodes)
        + 4.0 * _mean(errors['u_velocity'] ** 2, elements)
        # the surface takes the top level's areas, where every column is wet
        + 0.5 * _mean(errors['sea_surface_height'] ** 2, testing.NODE_AREAS)
    )
    # v_velocity, which has no weight, is not scored, its error and all
    total = loss.evaluate_total({KEY: forecast}, {KEY: target})
    np.testing.assert_allclose(np.asarray(total.data), expected, rtol=RTOL)

  @parameterized.named_parameters(
      ('area_and_ocean_mask', True, True),
      ('area_alone', True, False),
      ('ocean_mask_alone', False, True),
  )
  def test_weighs_by_area_and_ocean_mask_together_or_apart(
      self, by_area, by_mask
  ):
    stepper = testing.dry_cell_stepper()
    forecast, target, errors = testing.forecast_with_errors(stepper)
    names = ('temperature', 'sea_surface_height')
    weight_by = []
    if by_area:
      weight_by.append(losses.unstructured_mesh_area_weighting(stepper, names))
    if by_mask:
      weight_by.append(
          losses.unstructured_mesh_ocean_mask_weighting(stepper, names)
      )
    evaluator = evaluators.Evaluator(
        metrics={'mse': deterministic_losses.MSE()},
        aggregators=aggregation.Aggregator(
            dims_to_reduce=losses.DIMS_TO_REDUCE, weight_by=weight_by
        ),
    )
    # the light stepper's columns have the same area on every level, and every
    # column holds ocean at the top
    areas = np.broadcast_to(testing.NODE_AREAS[:, None], (6, 3))
    ocean = _ocean(testing.NODE_WET_LEVELS)
    weights = (areas if by_area else 1.0) * (ocean if by_mask else 1.0)
    surface = testing.NODE_AREAS if by_area else np.ones(6)
    expected = _mean(errors['temperature'] ** 2, weights) + _mean(
        errors['sea_surface_height'] ** 2, surface
    )
    total = evaluator.evaluate_total(
        {name: forecast[name] for name in names},
        {name: target[name] for name in names},
    )
    np.testing.assert_allclose(np.asarray(total.data), expected, rtol=RTOL)


def _with_a_dry_middle_level(stepper):
  """Patches `stepper`'s type to hold no ocean on its second level."""
  mask = stepper.ocean_mask
  nodes = np.asarray(mask[coordinates.NODES].data).copy()
  nodes[:, 1] = False
  mask[coordinates.NODES] = cx.field(
      nodes, cx.get_coordinate(mask[coordinates.NODES])
  )
  return mock.patch.object(
      type(stepper),
      'ocean_mask',
      new_callable=mock.PropertyMock,
      return_value=mask,
  )


def _water_below_a_level_with_none(stepper):
  # one weight for each of the two levels that hold ocean, the top and the
  # third, so that only the gap between them is refused
  with _with_a_dry_middle_level(stepper):
    return losses.unstructured_mesh_variable_scaler(
        stepper, {'salinity': (1.0, 2.0)}
    )


# What the loss's pieces refuse, each a function of the small mesh's stepper.
_REFUSALS: dict[str, Callable[[testing.LightStepper], object]] = {
    # variables the stepper does not take
    'weights_by_area_of_another_variable': lambda s: (
        losses.unstructured_mesh_area_weighting(s, ('density',))
    ),
    'weights_by_mask_of_another_variable': lambda s: (
        losses.unstructured_mesh_ocean_mask_weighting(s, ('density',))
    ),
    # levels the mask cannot be restricted to
    'a_level_it_lacks': lambda s: losses.unstructured_mesh_ocean_mask_weighting(
        s, ('temperature',), level=3
    ),
    'a_bool_level': lambda s: losses.unstructured_mesh_ocean_mask_weighting(
        s, ('temperature',), level=True
    ),
    'the_surface_on_a_level': (
        lambda s: losses.unstructured_mesh_ocean_mask_weighting(
            s, ('sea_surface_height',), level=0
        )
    ),
    'a_level_without_ocean': (
        lambda s: losses.unstructured_mesh_ocean_mask_weighting(
            testing.dry_cell_stepper(node_wet_levels=np.full(6, 2)),
            ('temperature',),
            level=2,
        )
    ),
    # weights that are not one positive number, or one per wet level
    'a_zero_weight': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': 0.0}
    ),
    'a_negative_weight': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': -1.0}
    ),
    'a_weight_not_finite': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': np.nan}
    ),
    'a_bool_weight': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': True}
    ),
    'a_string_weight': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': _A_STRING}
    ),
    'no_weights_per_level': lambda s: losses.unstructured_mesh_variable_scaler(
        s, {'salinity': ()}
    ),
    'too_few_weights_per_level': (
        lambda s: losses.unstructured_mesh_variable_scaler(
            s, {'salinity': (1.0, 2.0)}
        )
    ),
    'a_negative_weight_on_a_level': (
        lambda s: losses.unstructured_mesh_variable_scaler(
            s, {'salinity': (1.0, -2.0, 3.0)}
        )
    ),
    'weights_per_level_off_the_levels': (
        lambda s: losses.unstructured_mesh_variable_scaler(
            s, {'sea_surface_height': (1.0, 2.0, 3.0)}
        )
    ),
    'water_below_a_level_with_none': _water_below_a_level_with_none,
}


class RefusalTest(parameterized.TestCase):

  @parameterized.named_parameters(_REFUSALS.items())
  def test_refuses(self, refuse):
    with self.assertRaises(ValueError):
      refuse(testing.dry_cell_stepper())


if __name__ == '__main__':
  absltest.main()
