"""Tests of random processes whose state the model holds."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import random_processes as random_processes_lib
from neuralgcm.plus import test_utils
from terrax.core import random_processes


def _grid():
  return test_utils.small_grids(False).model.lon_lat_grid


def _random_field_scales():
  return dict(
      ylm_map=test_utils.small_grids(False).model,
      dt=np.timedelta64(30, 'm'),
      sim_units=test_utils.SIM_UNITS,
      n_fields=2,
      correlation_time_type=nnx.Param,
      correlation_length_type=nnx.Param,
  )


def _random_field():
  """A random field whose state the caller holds."""
  grf_cls = random_processes.FunctionalVectorizedGaussianRandomField
  return grf_cls.with_range_of_scales(**_random_field_scales())


def _stateful_random_field():
  """The same field holding its own state, as in a terrax model."""
  grf_cls = random_processes.VectorizedGaussianRandomField
  return grf_cls.with_range_of_scales(
      **_random_field_scales(), rngs=nnx.Rngs(0)
  )


def _assert_fields_equal(test, actual, expected):
  test.assertEqual(actual.coordinate, expected.coordinate)
  np.testing.assert_array_equal(actual.data, expected.data)


class RandomnessTest(absltest.TestCase):

  def test_process_holding_state_raises(self):
    with self.subTest('stateful_process'):
      with self.assertRaisesRegex(ValueError, 'Random process holds state'):
        # A stateful field is not of the type taken; the check is at runtime too.
        random_processes_lib.RandomProcess(
            _stateful_random_field(),  # pyrefly: ignore[bad-argument-type]
            _grid(),
        )
    with self.subTest('stateful_sampler'):
      # A sampler recording its draws to a tape holds state of its own.
      field = _random_field()
      recording = random_processes.RecordingSampler.with_fixed_tape_length(
          field.sampler, max_steps=3
      )
      field.samplers['modal_normal'] = recording
      with self.assertRaisesRegex(ValueError, 'Random process holds state'):
        random_processes_lib.RandomProcess(field, _grid())

  def test_matches_stateful_process(self):
    grid = _grid()
    shared = random_processes_lib.RandomProcess(_random_field(), grid)
    reference = _stateful_random_field()
    rng = cx.field(jax.random.key(3))
    reference.unconditional_sample(rng)
    state = shared.initial_state(rng)
    for step in range(2):
      with self.subTest(step=step):
        _assert_fields_equal(
            self, shared.value(state), reference.state_values(grid)
        )
        reference.advance()
        state = shared.advanced_state(state)
    self.assertEqual(
        shared.sample_shape().coordinate, shared.value(state).coordinate
    )

  def test_initial_states_split_the_key_in_order(self):
    processes = {
        name: random_processes_lib.RandomProcess(_random_field(), _grid())
        for name in ['a', 'b']
    }
    rng = cx.field(jax.random.key(3))
    states = random_processes_lib.initial_random_states(processes, rng)
    self.assertEqual(list(states), ['a', 'b'])
    keys = jax.random.split(jax.random.key(3), 2)
    for name, key in zip(processes, keys):
      expected = processes[name].initial_state(cx.field(key))
      _assert_fields_equal(
          self,
          processes[name].value(states[name]),
          processes[name].value(expected),
      )

  def test_initial_states_without_processes_need_no_key(self):
    self.assertEqual(random_processes_lib.initial_random_states({}, None), {})

  def test_initial_states_without_key_raise(self):
    processes = {
        'a': random_processes_lib.RandomProcess(_random_field(), _grid())
    }
    with self.assertRaisesRegex(ValueError, r"\['a'\] need an rng"):
      random_processes_lib.initial_random_states(processes, None)


if __name__ == '__main__':
  absltest.main()
