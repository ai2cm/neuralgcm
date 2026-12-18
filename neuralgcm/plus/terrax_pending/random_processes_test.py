"""Tests that the pending random field matches terrax's stateful field."""

from absl.testing import absltest
import chex
import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus.terrax_pending import random_processes as pending_random_processes
import numpy as np
from terrax.core import coordinates
from terrax.core import random_processes
from terrax.core import spherical_harmonics
from terrax.core import typing
from terrax.core import units


def _ylm_map() -> spherical_harmonics.FixedYlmMapping:
  return spherical_harmonics.FixedYlmMapping(
      coordinates.LonLatGrid.T21(), coordinates.SphericalHarmonicGrid.T21()
  )


def _stateful(ylm_map) -> random_processes.VectorizedGaussianRandomField:
  """Returns three fields of terrax's stateful class."""
  return random_processes.VectorizedGaussianRandomField.with_range_of_scales(
      ylm_map=ylm_map,
      dt=np.timedelta64(1, 'h'),
      sim_units=units.DEFAULT_UNITS,
      n_fields=3,
      rngs=nnx.Rngs(0),
  )


def _functional(
    ylm_map,
) -> pending_random_processes.FunctionalVectorizedGaussianRandomField:
  """Returns the fields of `_stateful`, without state."""
  cls = pending_random_processes.FunctionalVectorizedGaussianRandomField
  return cls.with_range_of_scales(
      ylm_map=ylm_map,
      dt=np.timedelta64(1, 'h'),
      sim_units=units.DEFAULT_UNITS,
      n_fields=3,
  )


class FunctionalVectorizedGaussianRandomFieldTest(absltest.TestCase):

  def test_holds_no_state(self):
    functional = _functional(_ylm_map())
    state_variables = nnx.state(functional, typing.SimulationVariable)
    self.assertEmpty(jax.tree.leaves(state_variables))

  def test_state_held_by_caller_matches_state_held_by_module(self):
    ylm_map = _ylm_map()
    functional = _functional(ylm_map)
    rng = cx.field(jax.random.key(3))
    states = [functional.initial_state(rng)]
    for _ in range(3):
      states.append(functional.advanced_state(states[-1]))

    grf = _stateful(ylm_map)
    grf.unconditional_sample(rng)
    for i, state in enumerate(states):
      with self.subTest(f'step_{i}'):
        for coord in [None, ylm_map.ylm_grid, ylm_map.lon_lat_grid]:
          cx.testing.assert_fields_equal(
              functional.values_of_state(state, coord), grf.state_values(coord)
          )
      grf.advance()

  def test_state_held_by_caller_evolves(self):
    ylm_map = _ylm_map()
    grf = _functional(ylm_map)
    state = grf.initial_state(cx.field(jax.random.key(3)))
    other = grf.initial_state(cx.field(jax.random.key(4)))
    advanced = grf.advanced_state(state)
    with self.subTest('initial_state_depends_on_key'):
      self.assertFalse(
          np.array_equal(
              np.asarray(state.core.data), np.asarray(other.core.data)
          )
      )
    with self.subTest('advancing_counts_steps_and_keeps_key'):
      self.assertEqual(int(np.asarray(state.rng_step.data)), 0)
      self.assertEqual(int(np.asarray(advanced.rng_step.data)), 1)
      chex.assert_trees_all_equal(advanced.state_rng, state.state_rng)
    with self.subTest('advancing_changes_values'):
      self.assertFalse(
          np.array_equal(
              np.asarray(state.core.data), np.asarray(advanced.core.data)
          )
      )
    with self.subTest('values_have_coordinates_of_the_process'):
      self.assertEqual(
          grf.values_of_state(state).coordinate,
          cx.coords.compose(cx.SizedAxis('grf', 3), ylm_map.lon_lat_grid),
      )


if __name__ == '__main__':
  absltest.main()
