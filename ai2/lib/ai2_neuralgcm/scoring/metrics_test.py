"""Skill and bias maps of synthetic forecasts with a known error (`scoring_testing`)."""

from absl.testing import absltest
import numpy as np
import pandas as pd
import xarray

from ai2_neuralgcm.scoring import fields
from ai2_neuralgcm.scoring import metrics
from ai2_neuralgcm.scoring import scoring_testing as testing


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

  def test_weights_errors_by_cos_latitude(self):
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
    cosines = np.cos(np.deg2rad(testing.LATITUDES))
    expected = np.sqrt((cosines[1] + cosines[2]) / cosines.sum())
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
