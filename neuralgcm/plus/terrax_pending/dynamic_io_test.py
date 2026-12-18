"""Tests that the pending dynamic input functions match terrax's module."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus.terrax_pending import dynamic_io as pending_dynamic_io
from terrax.core import coordinates
from terrax.core import dynamic_io


def _dynamic_inputs(axis: cx.Coordinate) -> dict[str, dict[str, cx.Field]]:
  """Returns a dataset whose variables hold 10 at 00:00 and 20 at 12:00."""
  timedelta = coordinates.TimeDelta(np.arange(2, dtype='timedelta64[h]'))
  time = jdt.to_datetime('2000-01-01') + jdt.to_timedelta(12, 'h') * np.arange(
      2
  )
  values = np.array([10.0, 20.0])[:, np.newaxis] * np.ones(axis.shape)
  return {
      'abc': {
          'a': cx.field(values, timedelta, axis),
          'b': cx.field(-values, timedelta, axis),
          'time': cx.field(time, timedelta),  # pyrefly: ignore[bad-argument-type]
      }
  }


class SlicedDynamicInputsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='before_first_time',
          time='1999-12-31T18',
          expected=10.0,
      ),
      dict(testcase_name='at_first_time', time='2000-01-01T00', expected=10.0),
      dict(testcase_name='between_times', time='2000-01-01T06', expected=10.0),
      dict(testcase_name='at_second_time', time='2000-01-01T12', expected=20.0),
  )
  def test_gives_most_recent_values(self, time, expected):
    axis = cx.SizedAxis('x', 3)
    time = cx.field(jdt.to_datetime(time))  # pyrefly: ignore[bad-argument-type]
    actual = pending_dynamic_io.sliced_dynamic_inputs(
        _dynamic_inputs(axis), 'abc', {'a': axis}, time
    )
    chex.assert_trees_all_equal(
        actual, {'a': cx.field(np.full(3, expected), axis)}
    )

  def test_matches_dynamic_input_slice(self):
    axis = cx.SizedAxis('x', 3)
    keys_to_coords: dict[str, cx.Coordinate] = {'a': axis, 'b': axis}
    module = dynamic_io.DynamicInputSlice(keys_to_coords, observation_key='abc')
    dynamic_inputs = _dynamic_inputs(axis)
    time = cx.field(jdt.to_datetime('2000-01-01T13'))  # pyrefly: ignore[bad-argument-type]
    actual = pending_dynamic_io.sliced_dynamic_inputs(
        dynamic_inputs, 'abc', keys_to_coords, time
    )
    module.update_dynamic_inputs(dynamic_inputs)
    chex.assert_trees_all_equal(actual, module(time))

  @parameterized.named_parameters(
      dict(testcase_name='required', optional=False),
      dict(testcase_name='optional', optional=True),
  )
  def test_spec_matches_dynamic_input_slice(self, optional):
    axis = cx.SizedAxis('x', 3)
    keys_to_coords: dict[str, cx.Coordinate] = {'a': axis, 'b': axis}
    module = dynamic_io.DynamicInputSlice(
        keys_to_coords,
        observation_key='abc',
        optional_dynamic_spec=optional,
    )
    actual = pending_dynamic_io.dynamic_inputs_spec(
        'abc', keys_to_coords, optional
    )
    self.assertEqual(actual, module.inputs_spec)
    self.assertEqual(set(actual['abc']), {'a', 'b', 'time'})

  def test_without_dataset_raises(self):
    axis = cx.SizedAxis('x', 3)
    time = cx.field(jdt.to_datetime('2000-01-01T00'))  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(ValueError, "'missing' not found"):
      pending_dynamic_io.sliced_dynamic_inputs(
          _dynamic_inputs(axis), 'missing', {'a': axis}, time
      )

  def test_with_wrong_coordinate_raises(self):
    time = cx.field(jdt.to_datetime('2000-01-01T00'))  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(ValueError, 'Coordinate mismatch'):
      pending_dynamic_io.sliced_dynamic_inputs(
          _dynamic_inputs(cx.SizedAxis('x', 3)),
          'abc',
          {'a': cx.SizedAxis('x', 4)},
          time,
      )


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
