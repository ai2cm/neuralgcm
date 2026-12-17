"""Tests of copying a model's variables into a model with another operator."""

import copy

from absl.testing import absltest
import coordax as cx
import dacite
from flax import nnx
import jax
import jax_datetime as jdt
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import partial_init
from neuralgcm.plus import test_utils
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.scripts import make_demo_model_data
from neuralgcm.plus.scripts import make_flux_model_data
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import pytest
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing

# Sorts after the keys of the demo's operators, whose shared feature modules
# nnx names after the first of their parents in key order.
FLUX_KEY = 'era5:surface_and_toa_fluxes'
FLUX_PATTERN = f'operators/{FLUX_KEY}/*'
_PREFIX = 'surface_and_toa_flux'


def model_data():
  """The test's model data, with scale tables of the fluxes."""
  means = {k: 100.0 + i for i, k in enumerate(make_flux_model_data.VARIABLES)}
  stds = {k: 50.0 + i for i, k in enumerate(make_flux_model_data.VARIABLES)}
  tables = make_demo_model_data.scale_tables() | (
      make_flux_model_data.scale_tables(means, stds, _PREFIX)
  )
  return test_utils.model_data(
      demo_test_utils.grids().model.lon_lat_grid, tables
  )


def flux_operator(surface: dict) -> dict:
  """A `surface` operator of the fluxes, like the operator config `surface`."""
  operator = copy.deepcopy(surface)
  config = operator['config']
  config.pop('water_budget', None)
  config |= {
      'variables': list(make_flux_model_data.VARIABLES),
      'means': f'{_PREFIX}_means',
      'stds': f'{_PREFIX}_stds',
  }
  return operator


def _build(config: dict, seed: int = 0) -> model_lib.Model:
  return dacite.from_dict(
      model_lib.ModelConfig, config, config=dacite.Config(strict=True)
  ).build(parallelism.Mesh(), model_data(), nnx.Rngs(seed))


def _with_fluxes(config: dict, key: str = FLUX_KEY) -> dict:
  config = copy.deepcopy(config)
  config['operators'][key] = flux_operator(config['operators']['era5:surface'])
  return config


def _copy(source, target, patterns=(FLUX_PATTERN,)):
  """Copies parameters and statistics of `source` into `target`."""
  copied = []
  for kind in (nnx.Param, nnx_adapter.NORMALIZATION_STATISTICS):
    state, names = partial_init.copy_matching(
        nnx.state(source, kind), nnx.state(target, kind), patterns, 'variable'
    )
    nnx.update(target, state)
    copied.append(names)
  return copied


def _values(module, kind) -> dict[str, list[np.ndarray]]:
  return {
      training.variable_name(p): [
          np.asarray(x) for x in jax.tree.leaves(v.get_value())
      ]
      for p, v in nnx.to_flat_state(nnx.state(module, kind))
  }


def _assert_bitwise_equal(test, actual, expected):
  test.assertEqual(set(actual), set(expected))
  for k in expected:
    a, e = actual[k], expected[k]
    test.assertEqual(a.coordinate, e.coordinate, msg=k)
    # Leaves of the data, such as the days and seconds of times.
    for x, y in zip(
        jax.tree.leaves(a.data), jax.tree.leaves(e.data), strict=True
    ):
      x, y = np.asarray(x), np.asarray(y)
      test.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), msg=k)
      test.assertEqual(x.tobytes(), y.tobytes(), msg=k)


# The tiny model, whose pressure operator and physics read the same learned
# feature module, as the demo's operators and physics do.
def _tiny_config() -> dict:
  config = training_test_utils.tiny_model_config()
  config['operators']['era5:pressure']['config']['features'] = [
      'lon_lat',
      'surface_embedding',
  ]
  return config


def _tiny_with_fluxes(key: str = FLUX_KEY) -> dict:
  config = _tiny_config()
  config['operators'][key] = flux_operator({
      'type': 'surface',
      'config': {
          'network': training_test_utils.TINY_NETWORK,
          'features': ['lon_lat', 'surface_embedding'],
      },
  })
  return config


class CopyMatchingTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Building models takes seconds, and no test changes these.
    cls.source = _build(_tiny_config())

  def test_copies_matched_and_keeps_new(self):
    target = _build(_tiny_with_fluxes(), seed=1)
    fresh = _values(target, nnx.Param)
    params, statistics = _copy(self.source, target)
    expected = _values(self.source, nnx.Param)
    self.assertNotEmpty(params.new)
    self.assertTrue(
        all(n.startswith(f'operators/{FLUX_KEY}/') for n in params.new)
    )
    self.assertEqual(params.matched, sorted(expected))
    self.assertNotEmpty(statistics.new)
    actual = _values(target, nnx.Param)
    for name in params.matched:
      for a, e in zip(actual[name], expected[name], strict=True):
        np.testing.assert_array_equal(a, e, err_msg=name)
    for name in params.new:
      for a, e in zip(actual[name], fresh[name], strict=True):
        np.testing.assert_array_equal(a, e, err_msg=name)
    # Seeds 0 and 1 initialize the matched parameters differently, so the
    # copy is what makes them equal.
    self.assertTrue(
        any(
            not np.array_equal(a, e)
            for name in params.matched
            for a, e in zip(fresh[name], expected[name])
        )
    )

  def test_unnamed_new_parameters_raise(self):
    target = _build(_tiny_with_fluxes())
    with self.assertRaisesRegex(
        ValueError, 'missing from the source, which new_parameters does not'
    ):
      _copy(self.source, target, patterns=())

  def test_moved_shared_module_raises(self):
    # 'era5:fluxes' sorts before 'era5:pressure', so the feature module the
    # flux operator shares with the pressure operator and physics is named
    # after it: its parameters would be new, and trained with the operator.
    target = _build(_tiny_with_fluxes('era5:fluxes'))
    with self.assertRaisesRegex(
        ValueError,
        r'Source variables with no variable of the same name in the model'
        r" \(\d+\): \['operators/era5:pressure/.*surface_embedding",
    ):
      _copy(self.source, target, patterns=('operators/era5:fluxes/*',))

  def test_new_pattern_matching_source_raises(self):
    target = _build(_tiny_config())
    with self.assertRaisesRegex(
        ValueError, 'Source variables that new_parameters names as new'
    ):
      _copy(self.source, target, patterns=('operators/era5:pressure/*',))

  def test_other_shapes_raise(self):
    config = _tiny_config()
    operator = config['operators']['era5:pressure']['config']
    operator['variables'] = operator['variables'][:-1]
    with self.assertRaisesRegex(ValueError, 'Variables of other shapes'):
      _copy(self.source, _build(config))


class OperatorIndependenceTest(absltest.TestCase):

  @pytest.mark.slow
  def test_flux_operator_leaves_trajectory_bitwise_equal(self):
    """The demo model's trajectory is the same with the flux operator.

    The flux operator observes the state and nothing reads its outputs, so a
    model with it and the same parameters and statistics steps identically.
    The model's key is split into keys of the physics, the operators, the
    initializer and the shared random processes; the physics' does not depend
    on the number of operators.
    """
    source = _build(demo_test_utils.MODEL_CONFIG)
    demo_test_utils.randomize_statistics(source)
    target = _build(_with_fluxes(demo_test_utils.MODEL_CONFIG), seed=1)
    params, statistics = _copy(source, target)
    self.assertTrue(
        all(n.startswith(f'operators/{FLUX_KEY}/') for n in params.new)
    )
    self.assertNotEmpty(params.new)
    self.assertNotEmpty(statistics.new)
    # Statistics of the flux operator alone, not of the feature modules it
    # shares, as calibration would collect them.
    new_statistics = nnx.state(
        target,
        nnx.All(
            nnx.Any(*nnx_adapter.NORMALIZATION_STATISTICS),
            nnx.filterlib.PathContains(FLUX_KEY),
        ),
    )
    demo_test_utils.randomize_statistics(new_statistics, seed=1)
    nnx.update(target, new_statistics)

    grids = demo_test_utils.grids()
    grid = grids.model.lon_lat_grid
    levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
    # coordax fields hold jax_datetime values, but its signature omits them.
    time = cx.field(jdt.to_datetime(demo_test_utils.START))  # pyrefly: ignore[bad-argument-type]
    inputs = {
        'era5:pressure': test_utils.pressure_level_dataset(grid, levels, time)
    }
    forcings = demo_test_utils.forcings()
    rng = cx.field(jax.random.key(42))
    queries: typing.Queries = {
        'era5:pressure': {
            k: cx.coords.compose(levels, grid) for k in demo.CORE_PRESSURE_VARS
        },
        'era5:surface': {k: grid for k in demo.CORE_SURFACE_VARS},
        'era5:precip': {
            f'{k}_6hr': grid
            for k in ('total_precipitation', 'total_evaporation')
        },
    }
    with_fluxes: typing.Queries = dict(queries)
    with_fluxes[FLUX_KEY] = {k: grid for k in make_flux_model_data.VARIABLES}

    states = [m.initial_state(inputs, forcings, rng) for m in (source, target)]
    for step in range(3):
      with self.subTest(step=step):
        _assert_bitwise_equal(
            self, states[1].prognostics, states[0].prognostics
        )
        expected = source.observe(states[0], queries, forcings)
        actual = target.observe(states[1], with_fluxes, forcings)
        for k in queries:
          _assert_bitwise_equal(self, actual[k], expected[k])
        fluxes = actual[FLUX_KEY]
        self.assertTrue(
            all(np.isfinite(np.asarray(f.data)).all() for f in fluxes.values())
        )
      states = [m.step(s, forcings) for m, s in zip((source, target), states)]


if __name__ == '__main__':
  absltest.main()
