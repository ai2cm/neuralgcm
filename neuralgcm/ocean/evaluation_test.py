"""The forecast metrics, on the light stepper's small mesh with dry cells."""

from absl.testing import absltest
from neuralgcm.ocean import evaluation
from neuralgcm.ocean import testing
import numpy as np

KEY = testing.OCEAN_KEY
# float32 sums of a few dozen order-one products, and their square roots: a
# few dozen ulps.
RTOL = 64 * np.finfo(np.float32).eps


def _area_mean(values, areas) -> float:
  """The mean of `values` over cells of `areas`, weighted by them."""
  return float(np.sum(values * areas) / np.sum(areas))


class ForecastMetricsTest(absltest.TestCase):

  def test_scores_each_input_over_the_wet_area_and_on_each_level(self):
    stepper = testing.dry_cell_stepper()
    forecast, target, errors = testing.forecast_with_errors(stepper)
    metrics = evaluation.forecast_metrics(
        stepper, data_key=KEY, levels={'surface': 0, 'deep': 2}
    )
    values = metrics.evaluate_metrics({KEY: forecast}, {KEY: target})[KEY]
    nodes = testing.column_areas(testing.NODE_AREAS, testing.NODE_WET_LEVELS)
    elements = testing.column_areas(
        testing.ELEMENT_AREAS, testing.ELEMENT_WET_LEVELS
    )
    areas_of = {
        'temperature': nodes,
        'salinity': nodes,
        'u_velocity': elements,
        'v_velocity': elements,
        'sea_surface_height': testing.NODE_AREAS,
    }
    for name, areas in areas_of.items():
      error = errors[name]
      expected = {
          'rmse': np.sqrt(_area_mean(error**2, areas)),
          'bias': _area_mean(error, areas),
      }
      if areas.ndim == 2:
        for label, level in (('surface', 0), ('deep', 2)):
          on_level = np.where(np.arange(3) == level, areas, 0.0)
          expected[f'rmse_{label}'] = np.sqrt(_area_mean(error**2, on_level))
      for metric, value in expected.items():
        with self.subTest(f'{metric}/{name}'):
          np.testing.assert_allclose(
              np.asarray(values[metric][name].data),
              value,
              rtol=RTOL,
          )
    # the surface lies on no level, so it is not scored on one
    self.assertNotIn('sea_surface_height', values['rmse_surface'])

  def test_refuses_a_level_without_water(self):
    stepper = testing.dry_cell_stepper(node_wet_levels=np.full(6, 2))
    with self.assertRaises(ValueError):
      evaluation.forecast_metrics(stepper, data_key=KEY, levels={'deep': 2})


if __name__ == '__main__':
  absltest.main()
