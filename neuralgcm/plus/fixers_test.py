"""Tests for tendency and state fixer configuration."""

from absl.testing import absltest
import dacite
from neuralgcm.plus import fixers


class StateFixerSelectorTest(absltest.TestCase):

  def test_from_dict(self):
    selector = dacite.from_dict(
        fixers.StateFixerSelector,
        {'type': 'global_dry_air_mass'},
        config=dacite.Config(strict=True),
    )
    self.assertEqual(
        selector.adjusted_prognostics, frozenset({'log_surface_pressure'})
    )

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "type 'bogus'"):
      fixers.StateFixerSelector('bogus')

  def test_unexpected_field_raises(self):
    with self.assertRaises(dacite.UnexpectedDataError):
      fixers.StateFixerSelector('global_dry_air_mass', {'bogus': 1})

  def test_global_energy_from_dict(self):
    selector = dacite.from_dict(
        fixers.StateFixerSelector,
        {'type': 'global_energy', 'config': {'operator': 'fluxes'}},
        config=dacite.Config(strict=True),
    )
    self.assertEqual(selector.adjusted_prognostics, frozenset({'temperature'}))

  def test_global_energy_without_operator_raises(self):
    with self.assertRaises(dacite.MissingValueError):
      fixers.StateFixerSelector('global_energy')


class TendencyFixerSelectorTest(absltest.TestCase):

  def test_from_dict(self):
    selector = dacite.from_dict(
        fixers.TendencyFixerSelector,
        {'type': 'temperature_energy_balance', 'config': {'diagnostic': 'e'}},
        config=dacite.Config(strict=True),
    )
    self.assertEqual(selector.adjusted_prognostics, frozenset({'temperature'}))

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "type 'bogus'"):
      fixers.TendencyFixerSelector('bogus')

  def test_missing_diagnostic_raises(self):
    with self.assertRaises(dacite.MissingValueError):
      fixers.TendencyFixerSelector('temperature_energy_balance')


if __name__ == '__main__':
  absltest.main()
