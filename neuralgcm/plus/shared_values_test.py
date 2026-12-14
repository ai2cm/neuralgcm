"""Tests of modules reading shared values."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import shared_values
from neuralgcm.plus import test_utils
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import diagnostics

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
        shared_values.SharedValues(), **keys
    )
    _set(constraint, {_P_PLUS_E: p_plus_e})
    actual = constraint(inputs)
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

  def test_placeholders_are_restored(self):
    shared = shared_values.SharedValues()
    _set(shared, {'a': _field(0)})
    with shared.placeholders({'b': _field(1)}):
      self.assertEqual(set(shared.get(['b'])), {'b'})
    self.assertEqual(set(shared.values.get_value()), {'a'})

  def test_placeholders_are_restored_on_error(self):
    shared = shared_values.SharedValues()
    _set(shared, {'a': _field(0)})
    with self.assertRaisesRegex(RuntimeError, 'inside'):
      with shared.placeholders({'b': _field(1)}):
        raise RuntimeError('inside')
    self.assertEqual(set(shared.values.get_value()), {'a'})

  def test_invalid_var_to_constrain_raises(self):
    with self.assertRaisesRegex(ValueError, 'should be either'):
      shared_values.ConstrainWaterBudget(
          shared_values.SharedValues(),
          var_to_constrain='snow',
          precipitation_key='precipitation',
          evaporation_key='evaporation',
      )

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
        shared_values.ConstrainWaterBudget(
            shared,
            var_to_constrain='precipitation',
            precipitation_key='precipitation',
            evaporation_key='evaporation',
        ),
    ])
    shared_values.check_shared_keys(module, {'a', _P_PLUS_E}, 'Component')

  @parameterized.parameters('a', _P_PLUS_E)
  def test_check_shared_keys_raises_on_unavailable_key(self, missing):
    shared = shared_values.SharedValues()
    module = nnx.List([
        shared_values.SharedValueFeatures(shared, ['a']),
        shared_values.ConstrainWaterBudget(
            shared,
            var_to_constrain='precipitation',
            precipitation_key='precipitation',
            evaporation_key='evaporation',
        ),
    ])
    available = {'a', _P_PLUS_E} - {missing}
    with self.assertRaisesRegex(
        ValueError, f"Component reads shared values \\['{missing}'\\]"
    ):
      shared_values.check_shared_keys(module, available, 'Component')


if __name__ == '__main__':
  absltest.main()
