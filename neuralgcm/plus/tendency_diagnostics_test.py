"""Tests for tendency diagnostic configuration."""

from absl.testing import absltest
import dacite
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import tendency_diagnostics

_DIAGNOSTICS = demo_test_utils.MODEL_CONFIG['tendency_diagnostics']


class TendencyDiagnosticSelectorTest(absltest.TestCase):

  def test_from_dict(self):
    selector = dacite.from_dict(
        tendency_diagnostics.TendencyDiagnosticSelector,
        _DIAGNOSTICS['precip_and_evap'],
        config=dacite.Config(strict=True),
    )
    self.assertEqual(selector.observed_as, 'era5:precip')

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(ValueError, "type 'bogus'"):
      tendency_diagnostics.TendencyDiagnosticSelector('bogus')

  def test_unexpected_field_raises(self):
    with self.assertRaises(dacite.UnexpectedDataError):
      tendency_diagnostics.TendencyDiagnosticSelector(
          'precipitation_plus_evaporation', {'bogus': 1}
      )

  def test_unknown_operator_raises(self):
    selector = tendency_diagnostics.TendencyDiagnosticSelector(
        **_DIAGNOSTICS['precip_and_evap']
    )
    with self.assertRaisesRegex(ValueError, "reads operator 'era5:surface'"):
      selector.build(demo_test_utils.feature_context(), operators={})


if __name__ == '__main__':
  absltest.main()
