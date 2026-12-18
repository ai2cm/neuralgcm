"""Tests for assimilation correction configuration."""

from absl.testing import absltest
import dacite
import numpy as np
from neuralgcm.plus import assimilation
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import initializers

_SOURCE = demo_test_utils.MODEL_CONFIG['assimilation_sources']['pressure']


def _correction(**overrides):
  return dacite.from_dict(
      assimilation.AssimilationCorrectionConfig,
      _SOURCE['correction'] | overrides,
      config=dacite.Config(strict=True),
  )


class AssimilationCorrectionConfigTest(absltest.TestCase):

  def test_source_from_dict(self):
    source = dacite.from_dict(
        initializers.AssimilationSourceConfig,
        _SOURCE,
        config=dacite.Config(strict=True),
    )
    self.assertIsInstance(
        source.correction, assimilation.AssimilationCorrectionConfig
    )
    np.testing.assert_array_equal(
        source.levels().centers, demo_test_utils.PRESSURE_LEVELS
    )

  def test_timedelta(self):
    self.assertIsNone(_correction().timedelta_coord())
    timedelta = _correction(timedelta=['-6h', '0h']).timedelta_coord()
    assert timedelta is not None
    deltas = timedelta.deltas
    np.testing.assert_array_equal(
        deltas, np.array([-6, 0], dtype='timedelta64[h]')
    )

  def test_timedelta_without_zero_raises(self):
    with self.assertRaisesRegex(ValueError, 'must include zero'):
      _correction(timedelta=['-6h'])

  def test_reserved_feature_raises(self):
    with self.assertRaisesRegex(ValueError, 'reserved'):
      _correction(features={'names': ['input_state']})

  def test_feature_of_model_state_raises(self):
    context = demo_test_utils.build_context()
    built = features.build_features(
        demo_test_utils.feature_configs(['cnn_embedding']), context
    )
    with self.assertRaisesRegex(ValueError, 'inputs are not model states'):
      _correction(features={'names': ['cnn_embedding']}).build(
          built, context, initializers.AssimilationSourceConfig().levels()
      )


if __name__ == '__main__':
  absltest.main()
