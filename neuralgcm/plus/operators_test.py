"""Tests for observation operator configuration."""

from absl.testing import absltest
import dacite
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import operators

_SURFACE = demo_test_utils.MODEL_CONFIG['operators']['era5:surface']
_PRESSURE = demo_test_utils.MODEL_CONFIG['operators']['era5:pressure']


def _surface(**overrides):
  return operators.OperatorSelector('surface', _SURFACE['config'] | overrides)


class OperatorSelectorTest(absltest.TestCase):

  def test_from_dict(self):
    for value, cls in (
        (_PRESSURE, operators.PressureLevelsOperatorConfig),
        (_SURFACE, operators.SurfaceOperatorConfig),
    ):
      with self.subTest(value['type']):
        selector = dacite.from_dict(
            operators.OperatorSelector,
            value,
            config=dacite.Config(strict=True),
        )
        self.assertIsInstance(selector.operator, cls)

  def test_parses_water_budget_constraint(self):
    operator = _surface().operator
    # The selector types its operator as the base config; narrow to read it.
    assert isinstance(operator, operators.SurfaceOperatorConfig)
    self.assertEqual(
        operator.water_budget_constraint,
        operators.WaterBudgetConstraintConfig('mean_evaporation_rate'),
    )

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "Unknown Operator type 'bogus'"):
      operators.OperatorSelector('bogus', {})

  def test_unexpected_field_raises(self):
    with self.assertRaises(dacite.UnexpectedDataError):
      _surface(bogus=1)

  def test_reserved_feature_raises(self):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      _surface(features=['prognostics'])

  def test_duplicate_feature_raises(self):
    with self.assertRaisesRegex(ValueError, 'twice'):
      _surface(features=['lon_lat'], shared_randomness=['lon_lat'])

  def test_water_budget_of_unpredicted_variable_raises(self):
    with self.assertRaisesRegex(ValueError, 'not a predicted variable'):
      _surface(variables=['2m_temperature'])

  def test_water_budget_of_other_variable_raises(self):
    with self.assertRaisesRegex(ValueError, 'neither precipitation'):
      operators.WaterBudgetConstraintConfig('2m_temperature')


if __name__ == '__main__':
  absltest.main()
