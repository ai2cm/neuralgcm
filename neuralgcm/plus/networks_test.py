"""Tests for network configuration and the registry."""

from absl.testing import absltest
import dacite
from neuralgcm.plus import networks
from neuralgcm.plus import registry


class RegistryTest(absltest.TestCase):

  def test_register_twice_raises(self):
    reg = registry.Registry('Thing')

    @reg.register('a')
    class A:  # pylint: disable=unused-variable
      pass

    with self.assertRaisesRegex(ValueError, "'a' is already registered"):

      @reg.register('a')
      class B:  # pylint: disable=unused-variable
        pass


class NetworkSelectorTest(absltest.TestCase):

  def test_builds_config(self):
    selector = networks.NetworkSelector(
        'epd', {'hidden_size': 8, 'num_process_blocks': 2}
    )
    self.assertEqual(
        selector.network,
        networks.EpdConfig(hidden_size=8, num_process_blocks=2),
    )

  def test_unknown_type_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Unknown Network type 'mlp', available: \['epd'\]"
    ):
      networks.NetworkSelector('mlp', {})

  def test_unknown_option_raises(self):
    with self.assertRaises(dacite.UnexpectedDataError):
      networks.NetworkSelector(
          'epd', {'hidden_size': 8, 'num_process_blocks': 2, 'depth': 3}
      )

  def test_missing_option_raises(self):
    with self.assertRaises(dacite.MissingValueError):
      networks.NetworkSelector('epd', {'hidden_size': 8})

  def test_non_positive_size_raises(self):
    with self.assertRaisesRegex(ValueError, r"'hidden_size': 0"):
      networks.NetworkSelector(
          'epd', {'hidden_size': 0, 'num_process_blocks': 2}
      )


class LevelCnnConfigTest(absltest.TestCase):

  def test_empty_channels_raises(self):
    with self.assertRaisesRegex(ValueError, 'at least one'):
      networks.LevelCnnConfig(channels=[], kernel_size=3)

  def test_non_positive_kernel_raises(self):
    with self.assertRaisesRegex(ValueError, r"'kernel_size': 0"):
      networks.LevelCnnConfig(channels=[4], kernel_size=0)


if __name__ == '__main__':
  absltest.main()
