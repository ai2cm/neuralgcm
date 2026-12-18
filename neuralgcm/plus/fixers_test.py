"""Tests for state fixer configuration."""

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


if __name__ == '__main__':
  absltest.main()
