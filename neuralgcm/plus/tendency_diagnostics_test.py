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
      selector.build(demo_test_utils.feature_parts(), operators={})


class PrecipitationAndEvaporationConfigTest(absltest.TestCase):

  def _config(self, intervals, resolution='1h'):
    return tendency_diagnostics.PrecipitationAndEvaporationConfig(
        operator='op', intervals=intervals, resolution=resolution
    )

  def test_no_intervals_raises(self):
    with self.assertRaisesRegex(ValueError, 'needs an interval'):
      self._config({})

  def test_interval_not_multiple_of_resolution_raises(self):
    with self.assertRaisesRegex(ValueError, "'6hr' of '6h' must be a positive"):
      self._config({'6hr': '6h'}, resolution='4h')

  def test_non_positive_resolution_raises(self):
    with self.assertRaisesRegex(ValueError, 'resolution must be positive'):
      self._config({'6hr': '6h'}, resolution='0h')

  def test_unparseable_interval_raises_at_load(self):
    with self.assertRaises(ValueError):
      self._config({'6hr': 'six hours'})


if __name__ == '__main__':
  absltest.main()
