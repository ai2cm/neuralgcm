"""Tests for the features of learned components."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import numpy as np
from neuralgcm.plus import components
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import features
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import random_fields


def _context(**n_fields: int):
  """A build context with random fields of the given numbers of fields."""
  return demo_test_utils.build_context(
      random_fields={
          name: random_fields.RandomFieldConfig(n_fields=n)
          for name, n in n_fields.items()
      }
  )


def _component_features(built, context, *, names=(), random_fields=()):
  return components.component_features(
      component='Test',
      config=components.ComponentFeaturesConfig(
          names=list(names), random_fields=list(random_fields)
      ),
      features=built,
      context=context,
      own_key='prognostics',
      own_inputs=context.prognostics,
      reads_state=True,
  )


def _output_shapes(feature: features.Feature, shapes):
  """Shapes of the fields of `feature` for inputs of `shapes`."""
  call = lambda module, *args: module(*args)
  forcing_shapes = forcings_lib.forcing_shapes(feature.forcing_reads)
  return nnx.eval_shape(call, feature.compute, shapes, forcing_shapes, {})


class ComponentFeaturesConfigTest(absltest.TestCase):

  def test_duplicate_feature_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['lon_lat'\] twice"):
      components.ComponentFeaturesConfig(names=['lon_lat', 'lon_lat'])

  def test_random_field_named_like_feature_raises(self):
    with self.assertRaisesRegex(ValueError, r"\['grf'\] twice"):
      components.ComponentFeaturesConfig(names=['grf'], random_fields=['grf'])

  def test_non_positive_input_clip_raises(self):
    with self.assertRaisesRegex(ValueError, r"'input_clip': 0"):
      components.ComponentFeaturesConfig(input_clip=0)

  def test_check_reserved(self):
    config = components.ComponentFeaturesConfig(
        names=['lon_lat'], random_fields=['grf']
    )
    config.check_reserved('Physics', ['prognostics'])
    with self.assertRaisesRegex(
        ValueError, r"Physics .*\['grf'\] are reserved"
    ):
      config.check_reserved('Physics', ['grf'])


class ComponentFeaturesTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Building the demo's features is slow, so the tests share them.
    cls.context = _context(grf=2, other=4)
    cls.features = features.build_features(
        demo_test_utils.feature_configs(), cls.context
    )

  def test_normalized_keys(self):
    shapes = self.context.state_shapes
    component = _component_features(
        self.features,
        self.context,
        names=['cnn_embedding', 'lon_lat'],
        random_fields=['grf'],
    )
    keys = component.normalized_keys(shapes)
    self.assertIn('grf', keys)
    self.assertTrue(
        set(_output_shapes(self.features['cnn_embedding'], shapes)) <= keys
    )
    self.assertFalse(
        set(_output_shapes(self.features['lon_lat'], shapes)) & keys
    )
    self.assertNotIn('prognostics', keys)

  def test_declares_what_it_reads(self):
    component = _component_features(
        self.features,
        self.context,
        names=['surface_embedding'],
        random_fields=['other', 'grf'],
    )
    self.assertEqual(component.random_fields, ('other', 'grf'))
    self.assertEqual(
        component.forcing_reads,
        self.features['surface_embedding'].forcing_reads,
    )

  def test_samples_are_features(self):
    fields = self.context.random_fields
    component = _component_features(
        self.features,
        self.context,
        names=['lon_lat'],
        random_fields=['grf', 'other'],
    )
    states = random_fields.initial_random_states(
        fields, cx.field(jax.random.key(0))
    )
    samples = random_fields.random_samples(fields, states)
    out = component(demo_test_utils.prognostics(), {}, samples)
    for name in ('grf', 'other'):
      np.testing.assert_array_equal(
          out[name].data, samples[name].data, err_msg=name
      )

  def test_unknown_random_field_raises(self):
    with self.assertRaisesRegex(
        ValueError, r"Test reads random fields \['x'\] that are not"
    ):
      _component_features(self.features, self.context, random_fields=['x'])

  def test_select_unknown_raises(self):
    with self.assertRaisesRegex(ValueError, r"Physics reads features \['x'\]"):
      components.select(self.features, ['x'], 'Physics', reads_state=True)

  def test_select_state_feature_without_state_raises(self):
    with self.assertRaisesRegex(ValueError, 'cnn_embedding'):
      components.select(
          self.features, ['lon_lat', 'cnn_embedding'], 'Corr', reads_state=False
      )

  def test_select_without_state(self):
    selected = components.select(
        self.features, ['lon_lat'], 'Corr', reads_state=False
    )
    self.assertEqual(list(selected), ['lon_lat'])


if __name__ == '__main__':
  absltest.main()
