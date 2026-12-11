"""Tests for model timesteps."""

from absl.testing import absltest
from absl.testing import parameterized
from neuralgcm.plus import timesteps
import numpy as np
from terrax.core import units


class ParseTimedeltaTest(parameterized.TestCase):

  @parameterized.parameters(
      ('1h', 3600),
      ('20min', 1200),
      ('6 hours', 21600),
      ('1D', 86400),
  )
  def test_parses_whole_seconds(self, value, seconds):
    self.assertEqual(
        timesteps.parse_timedelta(value), np.timedelta64(seconds, 's')
    )

  def test_parse_duration_keeps_fractional_seconds(self):
    self.assertEqual(
        timesteps.parse_duration('1.33333 minutes'),
        np.timedelta64(79_999_800_000, 'ns'),
    )

  def test_raises_on_fractional_seconds(self):
    with self.assertRaisesRegex(ValueError, 'whole number of seconds'):
      timesteps.parse_timedelta('1.33333min')


class ModelTimestepsTest(parameterized.TestCase):

  def test_demo_timesteps(self):
    t = timesteps.TimestepsConfig(timestep='1h', dycore_substeps=3).build()
    self.assertEqual(t.timestep, np.timedelta64(3600, 's'))
    self.assertEqual(t.aggregate_every, t.timestep)
    self.assertEqual(t.physics_timestep, t.timestep)
    self.assertEqual(t.num_aggregation_steps, 1)
    self.assertEqual(t.num_physics_steps, 1)
    self.assertEqual(t.dycore_timestep, np.timedelta64(1200, 's'))

  def test_nested_counts(self):
    t = timesteps.TimestepsConfig(
        timestep='24h',
        aggregate_every='6h',
        physics_timestep='1h',
        dycore_substeps=4,
    ).build()
    self.assertEqual(t.num_aggregation_steps, 4)
    self.assertEqual(t.num_physics_steps, 6)
    self.assertEqual(t.dycore_timestep, np.timedelta64(900, 's'))

  def test_nondim_dycore_timestep_matches_reference_formula(self):
    t = timesteps.TimestepsConfig(timestep='1h', dycore_substeps=16).build()
    sim_units = units.get_si_units()
    expected = (
        sim_units.nondimensionalize_timedelta64(np.timedelta64(1, 'h')) / 16
    )
    self.assertEqual(t.nondim_dycore_timestep(sim_units), expected)

  @parameterized.named_parameters(
      dict(
          testcase_name='aggregate_does_not_divide_timestep',
          kwargs=dict(timestep='1h', aggregate_every='25min'),
          message='aggregate_every',
      ),
      dict(
          testcase_name='physics_does_not_divide_aggregate',
          kwargs=dict(timestep='1h', physics_timestep='25min'),
          message='physics_timestep',
      ),
      dict(
          testcase_name='aggregate_longer_than_timestep',
          kwargs=dict(timestep='1h', aggregate_every='2h'),
          message='aggregate_every',
      ),
      dict(
          testcase_name='substeps_not_whole_seconds',
          kwargs=dict(timestep='1h', dycore_substeps=7),
          message='dycore_substeps',
      ),
      dict(
          testcase_name='negative_timestep',
          kwargs=dict(timestep='-1h'),
          message='timestep must be positive',
      ),
      dict(
          testcase_name='zero_timestep',
          kwargs=dict(timestep='0s'),
          message='timestep must be positive',
      ),
      dict(
          testcase_name='negative_physics_timestep',
          kwargs=dict(timestep='1h', physics_timestep='-20min'),
          message='physics_timestep must be positive',
      ),
      dict(
          testcase_name='zero_substeps',
          kwargs=dict(timestep='1h', dycore_substeps=0),
          message='dycore_substeps',
      ),
  )
  def test_inconsistent_timesteps_raise_when_loaded(self, kwargs, message):
    with self.assertRaisesRegex(ValueError, message):
      timesteps.TimestepsConfig(**kwargs)


if __name__ == '__main__':
  absltest.main()
