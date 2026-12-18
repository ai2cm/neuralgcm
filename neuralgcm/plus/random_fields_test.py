"""Tests for random fields."""

from absl.testing import absltest
import coordax as cx
import jax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import random_fields
from neuralgcm.plus import test_utils
import numpy as np


class RandomFieldConfigTest(absltest.TestCase):

  def test_reversed_time_range_raises(self):
    with self.assertRaisesRegex(ValueError, 'exceeds max_time_hours'):
      random_fields.RandomFieldConfig(min_time_hours=10, max_time_hours=1)

  def test_reversed_length_range_raises(self):
    with self.assertRaisesRegex(ValueError, 'exceeds max_length_km'):
      random_fields.RandomFieldConfig(min_length_km=10, max_length_km=1)

  def test_no_fields_raises(self):
    with self.assertRaisesRegex(ValueError, r"'n_fields': 0"):
      random_fields.RandomFieldConfig(n_fields=0)


def _fields(**n_fields: int) -> dict[str, random_fields.RandomField]:
  """Random fields on the test grids with the given numbers of fields."""
  return {
      name: (
          random_fields.RandomFieldConfig(n_fields=n).build(
              demo_test_utils.grids(),
              np.timedelta64(1, 'h'),
              test_utils.SIM_UNITS,
          )
      )
      for name, n in n_fields.items()
  }


class RandomFieldsTest(absltest.TestCase):

  def test_sample_coord_is_that_of_samples(self):
    fields = _fields(a=3)
    states = random_fields.initial_random_states(
        fields, cx.field(jax.random.key(0))
    )
    sample = random_fields.random_samples(fields, states)['a']
    self.assertEqual(sample.coordinate, fields['a'].sample_coord)
    grid = demo_test_utils.grids().model.lon_lat_grid
    self.assertEqual(sample.shape, (3,) + grid.shape)

  def test_fields_of_one_key_are_independent(self):
    fields = _fields(a=2, b=2)
    states = random_fields.initial_random_states(
        fields, cx.field(jax.random.key(0))
    )
    samples = random_fields.random_samples(fields, states)
    self.assertFalse(np.array_equal(samples['a'].data, samples['b'].data))

  def test_advancing_changes_samples_and_keeps_names(self):
    fields = _fields(a=2, b=2)
    states = random_fields.initial_random_states(
        fields, cx.field(jax.random.key(0))
    )
    advanced = random_fields.advanced_random_states(fields, states)
    self.assertEqual(set(advanced), {'a', 'b'})
    before = random_fields.random_samples(fields, states)
    after = random_fields.random_samples(fields, advanced)
    for name in fields:
      self.assertFalse(
          np.array_equal(before[name].data, after[name].data), msg=name
      )

  def test_no_fields(self):
    rng = cx.field(jax.random.key(0))
    self.assertEqual(random_fields.initial_random_states({}, rng), {})

  def test_check_unknown_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Physics reads random fields \['x'\] that are not"
    ):
      random_fields.check_random_fields('Physics', ['a', 'x'], {'a'})


if __name__ == '__main__':
  absltest.main()
