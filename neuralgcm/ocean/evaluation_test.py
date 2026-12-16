"""The forecast metrics, on the light stepper's small mesh with dry cells."""

from absl.testing import absltest
from neuralgcm.ocean import evaluation
from neuralgcm.ocean import losses_test
import numpy as np

KEY = losses_test.KEY


class ForecastMetricsTest(absltest.TestCase):

  def test_scores_each_input_over_the_wet_area_and_on_each_level(self):
    stepper = losses_test._stepper()
    forecast, target, errors = losses_test._forecast_and_target(stepper)
    metrics = evaluation.forecast_metrics(
        stepper, data_key=KEY, levels={'surface': 0, 'deep': 2}
    )
    values = metrics.evaluate_metrics({KEY: forecast}, {KEY: target})[KEY]
    nodes = losses_test._areas(
        losses_test.NODE_AREAS, losses_test.NODE_WET_LEVELS
    )
    elements = losses_test._areas(
        losses_test.ELEMENT_AREAS, losses_test.ELEMENT_WET_LEVELS
    )
    areas_of = {
        'temperature': nodes,
        'salinity': nodes,
        'u_velocity': elements,
        'v_velocity': elements,
        'sea_surface_height': losses_test.NODE_AREAS,
    }
    for name, areas in areas_of.items():
      error = errors[name]
      expected = {
          'rmse': np.sqrt(losses_test._area_mean(error**2, areas)),
          'bias': losses_test._area_mean(error, areas),
      }
      if areas.ndim == 2:
        for label, level in (('surface', 0), ('deep', 2)):
          on_level = np.where(np.arange(3) == level, areas, 0.0)
          expected[f'rmse_{label}'] = np.sqrt(
              losses_test._area_mean(error**2, on_level)
          )
      for metric, value in expected.items():
        with self.subTest(f'{metric}/{name}'):
          np.testing.assert_allclose(
              np.asarray(values[metric][name].data),
              value,
              rtol=losses_test.RTOL,
          )
    # the surface lies on no level, so it is not scored on one
    self.assertNotIn('sea_surface_height', values['rmse_surface'])

  def test_refuses_a_level_without_water(self):
    stepper = losses_test._stepper(
        node_areas=losses_test._areas(losses_test.NODE_AREAS, np.full(6, 2))
    )
    with self.assertRaises(ValueError):
      evaluation.forecast_metrics(stepper, data_key=KEY, levels={'deep': 2})


if __name__ == '__main__':
  absltest.main()
