"""Tests for `terrax_model`."""

from absl.testing import absltest
import chex
import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import terrax_model
from neuralgcm.plus import test_utils
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import pytest
from terrax.core import api
from terrax.core import coordinates
from terrax.core import typing

_BATCH = cx.SizedAxis('batch', 1)
_ENSEMBLE = training_test_utils.ENSEMBLE


def _with_batch(tree):
  return jax.tree.map(
      lambda f: f.broadcast_like(cx.coords.compose(_BATCH, f.coordinate)),
      tree,
      is_leaf=cx.is_field,
  )


def _initialize(model: api.Model, inputs, forcings, rng) -> api.Model:
  """Vectorizes and initializes `model` as `RolloutTrainer` does."""
  batched = model.to_vectorized({
      typing.SimulationVariable: _BATCH,
      typing.DynamicInput: _BATCH,
  })
  batched.update_dynamic_inputs(forcings)
  ensemble = batched.to_vectorized({typing.SimulationVariable: _ENSEMBLE})
  # Its signature is hidden by the `ensure_unchanged_state_structure` decorator.
  ensemble.initialize_random_processes(rng)  # pyrefly: ignore[bad-argument-count]
  ensemble.assimilate(inputs)
  return ensemble


class TerraxModelTest(absltest.TestCase):

  @pytest.mark.slow
  def test_functional_model_matches_model_without_variables(self):
    model = training_test_utils.tiny_model()
    functional = terrax_model.TerraxFunctionalModel(model)
    self.assertEmpty(nnx.state(functional, typing.SimulationVariable))
    grid = demo_test_utils.grids().model.lon_lat_grid
    levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(
            grid,
            levels,
            # coordax fields hold jax_datetime values; its signature omits them.
            cx.field(jdt.to_datetime(demo_test_utils.START)),  # pyrefly: ignore[bad-argument-type]
        )
    }
    forcings = demo_test_utils.forcings()
    rng = cx.field(jax.random.key(42))

    state = functional.assimilate(
        functional.initial_state(rng), inputs, forcings
    )
    state = functional.advance(state, forcings)
    expected = model.step(model.initial_state(inputs, forcings, rng), forcings)
    # The functional model calls the model with the same values.
    chex.assert_trees_all_equal(state.prognostics, expected.prognostics)

  @pytest.mark.slow
  def test_matches_model_per_ensemble_member(self):
    model = training_test_utils.tiny_model()
    adapter = terrax_model.as_terrax_model(model)
    grid = demo_test_utils.grids().model.lon_lat_grid
    levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(
            grid,
            levels,
            # coordax fields hold jax_datetime values; its signature omits them.
            cx.field(jdt.to_datetime(demo_test_utils.START)),  # pyrefly: ignore[bad-argument-type]
        )
    }
    forcings = demo_test_utils.forcings()
    keys = jax.random.split(jax.random.key(42), _ENSEMBLE.size)
    pressure = cx.coords.compose(levels, grid)
    queries: typing.Queries = {
        'era5:pressure': {k: pressure for k in demo.CORE_PRESSURE_VARS}
    }
    steps = 2

    @nnx.jit
    def adapter_rollout(adapter, inputs, forcings, rng):
      vectorized = _initialize(adapter, inputs, forcings, rng)
      observations = []
      for _ in range(steps):
        vectorized.advance()
        observations.append(vectorized.observe(queries)['era5:pressure'])
      return observations

    @nnx.jit
    def model_rollout(model, key):
      state = model.initial_state(inputs, forcings, key)
      observations = []
      for _ in range(steps):
        state = model.step(state, forcings)
        observations.append(
            model.observe(state, queries, forcings)['era5:pressure']
        )
      return observations

    actual = adapter_rollout(
        adapter,
        _with_batch(inputs),
        _with_batch(forcings),
        cx.field(keys[None], _BATCH, _ENSEMBLE),
    )
    for member, key in enumerate(keys):
      expected = model_rollout(model, cx.field(key))
      for step in range(steps):
        for name, field in expected[step].items():
          with self.subTest(step=step, member=member, name=name):
            result = actual[step][name]
            dims = [d for d in result.dims if d not in ('batch', 'ensemble')]
            self.assertEqual(dims, list(field.dims))
            positions: dict[str | None, int] = {'batch': 0, 'ensemble': member}
            index = tuple(positions.get(d, slice(None)) for d in result.dims)
            # The adapter runs the members batched, which reorders float32
            # operations. Values near the kinks of the model's networks
            # amplify that at a few points to differences beyond 5% of a
            # field's spread on some CPUs, so the fields are compared by RMS:
            # it is at most 0.05% of the spread after two steps. Giving a
            # member another member's random key makes it 37% or more.
            data = np.asarray(field.data)
            rms = np.sqrt(np.mean((result.data[index] - data) ** 2))
            self.assertLess(rms, 0.05 * data.std())


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
