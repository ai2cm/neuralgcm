"""Skill and bias maps of synthetic forecasts with a known error (`scoring_testing`), and the CRPS and area weights
checked against terrax's, which the training evaluation uses."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
import numpy as np
import pandas as pd
from terrax.core import coordinates
from terrax.metrics import base
from terrax.metrics import probabilistic_metrics
from terrax.metrics import weighting
import xarray

from ngcm_tools.scoring import fields
from ngcm_tools.scoring import metrics
from ngcm_tools.scoring import scoring_testing as testing


def _scores(start_count: int = 3) -> metrics.Scores:
  """The scores of `start_count` start dates of `testing.ensemble`, each against its own random truth."""
  scores = metrics.Scores(fields.SKILL_FIELDS, fields.BIAS_FIELDS)
  for index in range(start_count):
    truth = testing.truth(seed=index)
    scores.add(
        testing.START + pd.Timedelta(days=11 * index),
        testing.ensemble(truth),
        truth,
    )
  return scores


class SkillTest(absltest.TestCase):

  def test_matches_the_known_error_of_each_field_at_every_lead(self):
    skill = _scores().skill()
    for name in ('z500', 'q850', 't2m'):
      at = {metrics.FIELD_DIM: name}
      np.testing.assert_allclose(
          skill.rmse.sel(at), testing.expected_rmse(), rtol=1e-12
      )
      np.testing.assert_allclose(
          skill.rmse_ensemble_mean.sel(at),
          testing.expected_ensemble_mean_rmse(),
          rtol=1e-12,
      )
      np.testing.assert_allclose(
          skill.crps.sel(at), testing.expected_crps(), rtol=1e-12
      )
      np.testing.assert_allclose(
          skill.bias.sel(at), testing.expected_global_mean_bias(), rtol=1e-12
      )

  def test_leaves_an_accumulation_undefined_at_lead_0_only(self):
    rmse = _scores().skill().rmse.sel({metrics.FIELD_DIM: 'tp6h'})
    self.assertTrue(np.isnan(rmse.sel({fields.LEAD_DIM: 0})))
    np.testing.assert_allclose(
        rmse.isel({fields.LEAD_DIM: slice(1, None)}),
        testing.expected_rmse()[1:],
    )

  def test_weights_errors_by_latitude_band_area(self):
    truth = testing.truth(seed=0)
    ensemble = truth.copy()
    # an error of 1 at the equatorward latitudes only, in both members
    error = xarray.DataArray(
        [0.0, 1.0, 1.0, 0.0],
        dims=['latitude'],
        coords={'latitude': testing.LATITUDES},
    )
    ensemble = xarray.concat(
        [ensemble + error, ensemble + error], dim=fields.MEMBER_DIM
    )
    scores = metrics.Scores((fields.Field(fields.TEMPERATURE, 850),), ())
    scores.add(testing.START, ensemble, truth)
    # the bands of -60, -20, 20 and 60 degrees run from -90, -40, 0, 40 to -40, 0, 40, 90 degrees
    bounds = np.deg2rad([-90.0, -40.0, 0.0, 40.0, 90.0])
    areas = np.diff(np.sin(bounds))
    expected = np.sqrt((areas[1] + areas[2]) / areas.sum())
    np.testing.assert_allclose(
        scores.skill().rmse.sel({fields.LEAD_DIM: 168}), [expected]
    )

  def test_keeps_each_start_dates_scores(self):
    per_start = _scores(start_count=2).per_start()
    self.assertEqual(per_start.sizes[metrics.START_DIM], 2)
    self.assertEqual(per_start.sizes[fields.MEMBER_DIM], 2)
    np.testing.assert_allclose(
        np.sqrt(
            per_start.ensemble_mean_squared_error.sel(
                {metrics.FIELD_DIM: 'u200'}
            )
        ),
        np.broadcast_to(
            testing.expected_ensemble_mean_rmse(), (2, len(fields.LEAD_HOURS))
        ),
    )


class TerraxAgreementTest(parameterized.TestCase):
  """The scores agree with terrax's `CRPS` metric and `GridAreaWeighting` on the TL63 grid."""

  def setUp(self):
    super().setUp()
    self.grid = coordinates.LonLatGrid.TL63()
    self.longitude = np.asarray(self.grid.fields['longitude'].data)
    self.latitude = np.asarray(self.grid.fields['latitude'].data)

  def _terrax_weights(self) -> np.ndarray:
    """terrax's area weights of a field on the grid, normalized to mean 1."""
    field = cx.field(np.zeros(self.grid.shape), self.grid)
    weights = np.asarray(
        weighting.GridAreaWeighting().weights(field).data, dtype=float
    )
    return weights / weights.mean()

  @parameterized.parameters(1, -1)
  def test_area_weights_are_terraxs_in_either_latitude_order(self, order):
    latitude = xarray.DataArray(
        self.latitude[::order],
        dims=['latitude'],
        coords={'latitude': self.latitude[::order]},
    )
    ours = metrics.area_weights(latitude).sel(latitude=self.latitude).values
    # terrax's weights are constant along longitude, and in float32: the difference of the sines of a band's
    # bounds loses about 1e-5 of its relative precision
    np.testing.assert_allclose(ours, self._terrax_weights()[0], rtol=1e-4)

  @parameterized.parameters(2, 4)
  def test_crps_and_its_area_mean_are_terraxs(self, members):
    rng = np.random.default_rng(members)
    shape = (self.longitude.size, self.latitude.size)
    ensemble = rng.normal(size=(members, *shape)).astype(np.float32)
    truth = rng.normal(size=shape).astype(np.float32)

    crps_metric = probabilistic_metrics.CRPS()
    statistics = base.compute_unique_statistics_for_all_metrics(
        {'crps': crps_metric},
        {'x': cx.field(ensemble, cx.SizedAxis('ensemble', members), self.grid)},
        {'x': cx.field(truth, self.grid)},
    )
    terrax_crps = np.asarray(
        crps_metric.values_from_mean_statistics(statistics)['x'].data
    )
    terrax_mean = (terrax_crps * self._terrax_weights()).mean()

    coords = {'longitude': self.longitude, 'latitude': self.latitude}
    ours = metrics._crps(  # pylint: disable=protected-access
        xarray.DataArray(
            ensemble,
            dims=[fields.MEMBER_DIM, 'longitude', 'latitude'],
            coords=coords,
        ),
        xarray.DataArray(truth, dims=['longitude', 'latitude'], coords=coords),
    )
    np.testing.assert_allclose(ours.values, terrax_crps, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        float(metrics._area_mean(ours)),  # pylint: disable=protected-access
        terrax_mean,
        rtol=1e-6,
    )


class BiasMapsTest(absltest.TestCase):

  def test_is_the_known_bias_at_days_1_3_and_7(self):
    bias_maps = _scores().bias_maps()
    self.assertEqual(
        sorted(bias_maps.data_vars),
        sorted(field.name for field in fields.BIAS_FIELDS),
    )
    for name in ('z500', 'q700', 'tp6h', 't2m'):
      for lead in fields.BIAS_LEAD_HOURS:
        np.testing.assert_allclose(
            bias_maps[name]
            .sel({fields.LEAD_DIM: lead})
            .transpose('longitude', 'latitude'),
            (1 + lead / 24) * testing.bias(),
            rtol=1e-12,
        )
    self.assertEqual(bias_maps.attrs['start_count'], 3)
    self.assertEqual(bias_maps['t850'].attrs['units'], 'K')


class ScoresRefusalTest(absltest.TestCase):

  def test_refuses_a_single_member(self):
    truth = testing.truth(seed=0)
    with self.assertRaisesRegex(ValueError, 'at least 2 members'):
      metrics.Scores(fields.SKILL_FIELDS, ()).add(
          testing.START, testing.ensemble(truth, members=1), truth
      )

  def test_refuses_a_forecast_without_a_scored_variable(self):
    truth = testing.truth(seed=0)
    ensemble = testing.ensemble(truth).drop_vars(fields.TEMPERATURE_2M)
    with self.assertRaisesRegex(ValueError, 't2m'):
      metrics.Scores(fields.SKILL_FIELDS, ()).add(
          testing.START, ensemble, truth
      )

  def test_refuses_to_score_before_any_start_date(self):
    with self.assertRaisesRegex(ValueError, 'no start date'):
      metrics.Scores(fields.SKILL_FIELDS, ()).skill()


if __name__ == '__main__':
  absltest.main()
