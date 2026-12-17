"""Tests of modules reading shared values."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import shared_values
from neuralgcm.plus import test_utils
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import dynamic_io
from terrax.core import random_processes
from terrax.core import typing

_P_PLUS_E = 'precipitation_plus_evaporation_rate'


class _Identity(nnx.Module):

  def __call__(self, inputs):
    return inputs


def _grid():
  return test_utils.small_grids(False).model.lon_lat_grid


def _field(seed):
  grid = _grid()
  data = np.random.default_rng(seed).normal(size=grid.shape) * 1e-4
  return cx.field(data.astype(np.float32), grid)


def _set(module, values):
  """Sets shared values as `NnxAdapter.apply` does when called by a model."""
  for _, m in nnx.iter_modules(module):
    if isinstance(m, shared_values.SharedValues):
      m.update_dynamic_inputs(shared_values.with_shared_values({}, values))


_SST = 'sea_surface_temperature'
_START = '2000-01-01'


def _forcing_slice(key='ocean', grid=None):
  return dynamic_io.DynamicInputSlice(
      keys_to_coords={_SST: _grid() if grid is None else grid},
      observation_key=key,
  )


def _forcings():
  """A dataset whose sea surface temperature is 280 at 00:00 and 290 at 12:00."""
  grid = _grid()
  timedelta = coordinates.TimeDelta(np.arange(2, dtype='timedelta64[h]'))
  time = jdt.to_datetime(_START) + jdt.to_timedelta(12, 'h') * np.arange(2)
  values = np.array([280.0, 290.0])[:, None, None] * np.ones(grid.shape)
  return {
      'ocean': {
          _SST: cx.field(values, timedelta, grid),
          'time': cx.field(time, timedelta),  # pyrefly: ignore[bad-argument-type]
      }
  }


def _time(hour):
  time = jdt.to_datetime(_START) + jdt.to_timedelta(hour, 'h')
  return cx.field(time)  # pyrefly: ignore[bad-argument-type]


def _random_field(seed=0):
  grids = test_utils.small_grids(False)
  grf_cls = random_processes.VectorizedGaussianRandomField
  return grf_cls.with_range_of_scales(
      ylm_map=grids.model,
      dt=np.timedelta64(30, 'm'),
      sim_units=test_utils.SIM_UNITS,
      n_fields=2,
      correlation_time_type=nnx.Param,
      correlation_length_type=nnx.Param,
      rngs=nnx.Rngs(seed),
  )


def _assert_fields_equal(test, actual, expected):
  test.assertEqual(actual.coordinate, expected.coordinate)
  np.testing.assert_array_equal(actual.data, expected.data)


class SharedValuesTest(parameterized.TestCase):

  @parameterized.parameters('precipitation', 'evaporation')
  def test_constrain_water_budget_matches_terrax(self, var_to_constrain):
    p_plus_e = _field(0)
    # Other inputs pass through unchanged.
    inputs = {var_to_constrain: _field(1), 'other': _field(2)}
    keys = dict(
        var_to_constrain=var_to_constrain,
        precipitation_key='precipitation',
        evaporation_key='evaporation',
    )
    diagnostic = diagnostics.InstantDiagnostic(
        _Identity(), {_P_PLUS_E: _grid()}
    )
    diagnostic({_P_PLUS_E: p_plus_e})
    expected = atm_transforms.ConstrainWaterBudget(
        p_plus_e_diagnostic=diagnostic, **keys
    )(inputs)
    constraint = shared_values.ConstrainWaterBudget(
        p_plus_e_key=_P_PLUS_E, **keys
    )
    actual = constraint(inputs | {_P_PLUS_E: p_plus_e})
    self.assertEqual(set(actual), set(expected))
    for k in expected:
      np.testing.assert_array_equal(actual[k].data, expected[k].data)
    # The constraint binds somewhere.
    self.assertFalse(
        np.array_equal(
            np.asarray(actual[var_to_constrain].data),
            np.asarray(inputs[var_to_constrain].data),
        )
    )

  def test_constrain_water_budget_values(self):
    axis = cx.SizedAxis('x', 3)
    constraint = shared_values.ConstrainWaterBudget(
        var_to_constrain='evaporation',
        precipitation_key='precipitation',
        evaporation_key='evaporation',
        p_plus_e_key=_P_PLUS_E,
    )
    actual = constraint({
        'evaporation': cx.field(np.array([-3.0, 1.0, -1.0]), axis),
        _P_PLUS_E: cx.field(np.array([-2.0, -2.0, 5.0]), axis),
    })
    # Evaporation is at most zero and at most P+E, and precipitation is the
    # rest of the budget.
    self.assertEqual(set(actual), {'evaporation', 'precipitation'})
    np.testing.assert_array_equal(
        actual['evaporation'].data, [-3.0, -2.0, -1.0]
    )
    np.testing.assert_array_equal(actual['precipitation'].data, [1.0, 0.0, 6.0])

  def test_constrain_water_budget_without_budget_raises(self):
    constraint = shared_values.ConstrainWaterBudget(
        var_to_constrain='evaporation',
        precipitation_key='precipitation',
        evaporation_key='evaporation',
        p_plus_e_key=_P_PLUS_E,
    )
    with self.assertRaisesRegex(ValueError, f'{_P_PLUS_E} not in'):
      constraint({'evaporation': _field(0)})

  def test_invalid_var_to_constrain_raises(self):
    with self.assertRaisesRegex(ValueError, 'should be either'):
      shared_values.ConstrainWaterBudget(
          var_to_constrain='snow',
          precipitation_key='precipitation',
          evaporation_key='evaporation',
          p_plus_e_key=_P_PLUS_E,
      )

  def test_features_read_inputs_before_shared_values(self):
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['a', 'b']
    )
    _set(features, {'a': _field(0), 'b': _field(1)})
    inputs = {'a': _field(2), 'b': _field(3), 'other': _field(4)}
    actual = features(inputs)
    self.assertEqual(list(actual), ['a', 'b'])
    for k in actual:
      _assert_fields_equal(self, actual[k], inputs[k])

  def test_features_read_inputs_without_shared_values(self):
    # A component called directly has shared values that were never set.
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['a']
    )
    inputs = {'a': _field(2)}
    _assert_fields_equal(self, features(inputs)['a'], inputs['a'])

  def test_features_missing_from_inputs_and_shared_values_raise(self):
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['a', 'b']
    )
    with self.assertRaisesRegex(ValueError, r"\['a', 'b'\] not found"):
      features({'a': _field(0)})

  def test_features_return_requested_values(self):
    values = {'a': _field(0), 'b': _field(1)}
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['b']
    )
    _set(features, values)
    actual = features({})
    self.assertEqual(list(actual), ['b'])
    self.assertEqual(actual['b'].coordinate, values['b'].coordinate)
    np.testing.assert_array_equal(actual['b'].data, values['b'].data)

  def test_missing_value_raises(self):
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['c']
    )
    _set(features, {'a': _field(0)})
    with self.assertRaisesRegex(ValueError, r"\['c'\] not found"):
      features({})

  def test_missing_shared_values_raise(self):
    with self.assertRaisesRegex(ValueError, 'only set when called by a model'):
      shared_values.SharedValues().update_dynamic_inputs({'ocean': {}})

  def test_shared_values_are_read_only_by_key(self):
    shared = shared_values.SharedValues()
    shared.update_dynamic_inputs(
        shared_values.with_shared_values({}, {'a': cx.field(1.0)})
    )
    self.assertEqual(list(shared.get(['a'])), ['a'])
    with self.assertRaisesRegex(TypeError, 'SharedValues.get'):
      shared()

  def test_shared_values_are_not_context(self):
    features = shared_values.SharedValueFeatures(
        shared_values.SharedValues(), ['a']
    )
    context = nnx_adapter.NnxAdapter(features).init_context(None)
    self.assertEqual(jax.tree.leaves(context), [])

  def test_check_shared_keys_accepts_available_keys(self):
    shared = shared_values.SharedValues()
    module = nnx.List([
        shared_values.SharedValueFeatures(shared, ['a']),
        shared_values.SharedValueFeatures(shared, [_P_PLUS_E]),
    ])
    shared_values.check_shared_keys(module, {'a', _P_PLUS_E}, 'Component')

  @parameterized.parameters('a', _P_PLUS_E)
  def test_check_shared_keys_raises_on_unavailable_key(self, missing):
    shared = shared_values.SharedValues()
    module = nnx.List([
        shared_values.SharedValueFeatures(shared, ['a']),
        shared_values.SharedValueFeatures(shared, [_P_PLUS_E]),
    ])
    available = {'a', _P_PLUS_E} - {missing}
    with self.assertRaisesRegex(
        ValueError, f"Component reads shared values \\['{missing}'\\]"
    ):
      shared_values.check_shared_keys(module, available, 'Component')

  def test_check_shared_keys_accepts_own_forcings(self):
    shared = shared_values.SharedValues()
    module = shared_values.ForcingValueFeatures(shared, _forcing_slice())
    shared_values.check_shared_keys(module, set(), 'Component')


class ForcingValueFeaturesTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='at_first_time', hour=0, expected=280.0),
      dict(testcase_name='between_times', hour=6, expected=280.0),
      dict(testcase_name='at_second_time', hour=12, expected=290.0),
  )
  def test_reads_forcing_at_time_of_inputs(self, hour, expected):
    features = shared_values.ForcingValueFeatures(
        shared_values.SharedValues(), _forcing_slice()
    )
    time = _time(hour)
    named = shared_values.forcing_values([features], _forcings(), time)
    self.assertEqual(set(named), {_SST})
    actual = features({'time': time} | named)
    _assert_fields_equal(
        self, actual[_SST], cx.field(np.full(_grid().shape, expected), _grid())
    )

  def test_one_forcing_declared_twice_is_one_named_value(self):
    shared = shared_values.SharedValues()
    modules = [
        shared_values.ForcingValueFeatures(shared, _forcing_slice()),
        shared_values.ForcingValueFeatures(shared, _forcing_slice()),
    ]
    self.assertEqual(shared_values.forcing_names(modules), {_SST})

  @parameterized.named_parameters(
      dict(testcase_name='dataset', key='ice', grid=None),
      dict(testcase_name='coordinate', key='ocean', grid=cx.SizedAxis('x', 3)),
  )
  def test_differing_declarations_raise(self, key, grid):
    shared = shared_values.SharedValues()
    modules = [
        shared_values.ForcingValueFeatures(shared, _forcing_slice()),
        shared_values.ForcingValueFeatures(shared, _forcing_slice(key, grid)),
    ]
    with self.assertRaisesRegex(ValueError, f'Forcing {_SST!r} is read from'):
      shared_values.forcing_names(modules)

  def test_named_shapes_match_values(self):
    features = shared_values.ForcingValueFeatures(
        shared_values.SharedValues(), _forcing_slice()
    )
    time = _time(0)
    named = shared_values.forcing_values([features], _forcings(), time)
    shapes = features.named_shapes
    self.assertEqual(set(shapes), set(named))
    self.assertEqual(shapes[_SST].coordinate, named[_SST].coordinate)

  def test_reads_shared_values_behind_adapter(self):
    features = shared_values.ForcingValueFeatures(
        shared_values.SharedValues(), _forcing_slice()
    )
    adapter = nnx_adapter.NnxAdapter(features)
    forcings = _forcings()
    time = _time(12)
    named = shared_values.forcing_values([features], forcings, time)
    actual, _ = adapter.apply(
        adapter.init_context(None),
        shared_values.with_shared_values(forcings, named),
        lambda m: m({'time': time}),
    )
    _assert_fields_equal(self, actual[_SST], named[_SST])


class RandomnessTest(absltest.TestCase):

  def test_owned_sample_matches_stateful_process(self):
    grid = _grid()
    features = shared_values.OwnedRandomnessFeatures(
        _random_field(), grid, 'grf'
    )
    reference = _random_field()
    rng = cx.field(jax.random.key(3))
    reference.unconditional_sample(rng)
    state = features.initial_state(rng)
    for step in range(2):
      with self.subTest(step=step):
        actual = features({'grf': features.value(state)})
        _assert_fields_equal(self, actual['grf'], reference.state_values(grid))
        reference.advance()
        state = features.advanced_state(state)

  def test_owned_named_shapes_match_sample(self):
    features = shared_values.OwnedRandomnessFeatures(
        _random_field(), _grid(), 'grf'
    )
    sample = features.value(features.initial_state(cx.field(jax.random.key(0))))
    shapes = features.named_shapes
    self.assertEqual(list(shapes), ['grf'])
    self.assertEqual(shapes['grf'].coordinate, sample.coordinate)

  def test_owned_sample_missing_from_inputs_raises(self):
    features = shared_values.OwnedRandomnessFeatures(
        _random_field(), _grid(), 'grf'
    )
    with self.assertRaisesRegex(ValueError, "'grf' not found in inputs"):
      features({})

  def test_process_with_stateful_sampler_raises(self):
    # A sampler recording its draws to a tape holds state of its own.
    def field():
      field = _random_field()
      recording = random_processes.RecordingSampler.with_fixed_tape_length(
          field.sampler, max_steps=3
      )
      field.samplers['modal_normal'] = recording
      return field

    with self.assertRaisesRegex(ValueError, 'RecordingSampler sampler holding'):
      shared_values.OwnedRandomnessFeatures(field(), _grid(), 'grf')
    with self.assertRaisesRegex(ValueError, 'RecordingSampler sampler holding'):
      shared_values.SharedRandomProcess(field(), _grid())

  def test_shared_process_matches_stateful_process(self):
    grid = _grid()
    shared = shared_values.SharedRandomProcess(_random_field(), grid)
    reference = _random_field()
    rng = cx.field(jax.random.key(3))
    # A shared process is sampled as a group of one process.
    [key] = cx.cmap(lambda k: tuple(jax.random.split(k, 1)))(rng)
    reference.unconditional_sample(key)
    context = shared.init_context(rng)
    for step in range(2):
      with self.subTest(step=step):
        _assert_fields_equal(
            self, shared.value(context), reference.state_values(grid)
        )
        reference.advance()
        context = shared.advance(context)
    self.assertEqual(
        shared.sample_shape().coordinate, shared.value(context).coordinate
    )


class _HoldsState(nnx.Module):

  def __init__(self, child):
    self.child = child


class CheckHoldsNoStateTest(absltest.TestCase):

  def test_forcing_slice_read_directly_raises(self):
    module = _HoldsState(_forcing_slice())
    with self.assertRaisesRegex(ValueError, 'Component holds state at'):
      shared_values.check_holds_no_state(module, [], 'Component')

  def test_random_process_read_directly_raises(self):
    module = _HoldsState(_random_field())
    with self.assertRaisesRegex(ValueError, 'Component holds state at'):
      shared_values.check_holds_no_state(module, [], 'Component')

  def test_named_value_modules_are_allowed(self):
    module = _HoldsState(
        shared_values.ForcingValueFeatures(
            shared_values.SharedValues(), _forcing_slice()
        )
    )
    shared_values.check_holds_no_state(
        module, shared_values.named_value_modules(module), 'Component'
    )

  def test_caller_held_state_is_allowed(self):
    module = diagnostics.InstantDiagnostic(_Identity(), {'a': _grid()})
    with self.assertRaisesRegex(ValueError, 'Component holds state at'):
      shared_values.check_holds_no_state(module, [], 'Component')
    shared_values.check_holds_no_state(
        module, [], 'Component', caller_held=typing.Diagnostic
    )


if __name__ == '__main__':
  absltest.main()
