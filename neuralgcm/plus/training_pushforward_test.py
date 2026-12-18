"""Tests of the pushforward of rollouts in `training`."""

from unittest import mock

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import pytest
from terrax.core import coordinates
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.training import data_loading
from terrax.training import trainer as terrax_trainer

HOUR = np.timedelta64(1, 'h')
# Data of rollouts of one hourly target after a pushforward of one model step.
PUSHFORWARD = HOUR
WINDOW = coordinates.TimeDelta(np.arange(3) * HOUR)
TARGETS = {'era5:pressure': list(demo.CORE_PRESSURE_VARS)}


def _loss() -> training.LossEvaluator:
  aggregator = aggregation.Aggregator(
      dims_to_reduce=('ensemble', 'batch', 'pressure', 'longitude', 'latitude'),
      weight_by=[],
      scale_by=[],
  )
  return evaluators.FlattenedEvaluator(
      evaluators.Evaluator(
          metrics={'crps': probabilistic_losses.CRPS()},
          aggregators={'crps': aggregator},
      )
  )


def _batch(model, timedelta=WINDOW):
  """Inputs, forcings and queries of a batch of `model`'s rollouts."""
  datasets = training_test_utils.training_data()
  inputs_spec, forcings_spec = train.rollout_specs(
      timedelta, model.inputs_spec, model.forcings_spec, TARGETS, datasets
  )
  mesh = terrax_trainer.create_training_mesh(
      terrax_trainer.create_spmd_mesh(1, 1, 1, 1), {'horizontal': {}}
  )
  loader = data_loading.DataLoader(
      datasets, parallelism_mesh=mesh, loading_partition_schema='horizontal'
  )
  data = loader.build_eval_inputs(
      inputs_spec,
      forcings_spec,
      dataset_time_slice=None,
      batch_size_per_device=1,
      time_sample_offset=HOUR,
      batch_count=1,
  )
  inputs, forcings = next(iter(data))
  queries = train._target_coords(datasets, TARGETS)  # pylint: disable=protected-access
  return inputs, forcings, queries


def _rng(inputs) -> cx.Field:
  batch = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0].axes['batch']
  keys = jax.random.split(jax.random.key(0), batch.shape[0] * 2)
  return cx.field(
      keys.reshape(batch.shape[0], 2), batch, training_test_utils.ENSEMBLE
  )


class PushforwardTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.model = training_test_utils.tiny_model()
    cls.inputs, cls.forcings, cls.queries = _batch(cls.model)
    cls.rng = _rng(cls.inputs)
    cls.loss = _loss()

  def _loss_fn(self, pushforward=None, inputs=None):
    """Returns the rollout loss as a jitted function of the parameters."""
    graphdef, params, others = nnx.split(self.model, nnx.Param, ...)
    inputs = self.inputs if inputs is None else inputs
    kwargs = {} if pushforward is None else {'pushforward': pushforward}

    @jax.jit
    def loss_fn(params, inputs):
      model = nnx.merge(graphdef, params, others, copy=True)
      return training.rollout_loss(
          model,
          inputs,
          self.forcings,
          self.rng,
          self.loss,
          self.queries,
          **kwargs,
      )

    return lambda: loss_fn(params, inputs), params, loss_fn

  def test_zero_pushforward_is_unchanged(self):
    # Rollouts of two targets, the whole window.
    default, params, _ = self._loss_fn()
    _, _, zero = self._loss_fn(np.timedelta64(0, 's'))
    np.testing.assert_array_equal(zero(params, self.inputs), default())

  @pytest.mark.slow
  def test_scores_only_targets_after_pushforward(self):
    loss, _, _ = self._loss_fn(PUSHFORWARD)
    expected = loss()
    self.assertTrue(np.isfinite(expected))

    def replaced(before_pushforward):
      def replace(field):
        deltas = cx.coords.extract(
            field.coordinate, coordinates.TimeDelta
        ).deltas
        if before_pushforward:
          masked = (deltas > np.timedelta64(0, 's')) & (deltas <= PUSHFORWARD)
        else:
          masked = deltas > PUSHFORWARD
        axis = list(field.dims).index('timedelta')
        shape = [1] * field.ndim
        shape[axis] = -1
        data = np.where(masked.reshape(shape), np.nan, field.data)
        return cx.field(data, field.coordinate)

      return {
          key: (
              {
                  name: replace(f) if name != 'time' else f
                  for name, f in values.items()
              }
              if key in TARGETS
              else values
          )
          for key, values in self.inputs.items()
      }

    # Targets in the pushforward are not scored...
    nan_before, _, _ = self._loss_fn(PUSHFORWARD, replaced(True))
    np.testing.assert_array_equal(nan_before(), expected)
    # ...and those after it are.
    nan_after, _, _ = self._loss_fn(PUSHFORWARD, replaced(False))
    self.assertTrue(np.isnan(nan_after()))

  @pytest.mark.slow
  def test_no_gradient_through_pushforward(self):
    pushforward = training._pushforward  # pylint: disable=protected-access
    graphdef, params, others = nnx.split(self.model, nnx.Param, ...)

    @jax.jit
    def pushforward_state(params):
      states = []

      def recorded(*args):
        states.append(pushforward(*args))
        return states[-1]

      model = nnx.merge(graphdef, params, others, copy=True)
      with mock.patch.object(training, '_pushforward', recorded):
        training.rollout_loss(
            model,
            self.inputs,
            self.forcings,
            self.rng,
            self.loss,
            self.queries,
            pushforward=PUSHFORWARD,
        )
      return states[0]

    # The states at the end of the pushforward.
    state = pushforward_state(params)
    with self.subTest('ensemble_members_differ'):
      # Compared with jax: numpy's conversion of these sharded arrays indexes
      # them element by element.
      fields = [
          f
          for f in jax.tree.leaves(state.prognostics, is_leaf=cx.is_field)
          if 'ensemble' in f.dims
      ]
      self.assertNotEmpty(fields)
      self.assertTrue(
          any(
              bool(jnp.any(f.isel(ensemble=0).data != f.isel(ensemble=1).data))
              for f in fields
          )
      )

    _, params, loss_fn = self._loss_fn(PUSHFORWARD)
    grads = jax.grad(loss_fn)(params, self.inputs)
    # The gradient of rollouts from constant states, which are the states the
    # pushforward ends in.
    with mock.patch.object(training, '_pushforward', lambda *a: state):
      _, _, from_state_fn = self._loss_fn(PUSHFORWARD)
      expected = jax.grad(from_state_fn)(params, self.inputs)

    def leaky(model, initial_state, advance, init, forcings, rng, steps):
      # The pushforward without stop_gradient, differentiated throughout.
      state = initial_state(model, init, forcings, rng)
      return nnx.scan(
          lambda m, s: advance(m, s, forcings),
          in_axes=(None, nnx.Carry),
          out_axes=nnx.Carry,
          length=steps,
      )(model, state)

    with mock.patch.object(training, '_pushforward', leaky):
      _, _, leaky_fn = self._loss_fn(PUSHFORWARD)
      leaky_grads = jax.grad(leaky_fn)(params, self.inputs)

    def vector(tree):
      leaves = jax.tree.leaves(jax.device_get(tree))
      return np.concatenate([np.ravel(x) for x in leaves])

    def difference(actual):
      expected_vector = vector(expected)
      return np.linalg.norm(vector(actual) - expected_vector) / np.linalg.norm(
          expected_vector
      )

    self.assertTrue(np.any(vector(grads)))
    # The two compute the same operations after the pushforward, which XLA
    # fuses differently, so they differ by rounding: 0.45% (measured).
    # Gradients through the pushforward change them by 42%.
    self.assertLess(difference(grads), 0.05)
    self.assertGreater(difference(leaky_grads), 0.2)

  def test_invalid_pushforward_raises(self):
    for pushforward in (-HOUR, np.timedelta64(90, 'm')):
      with self.subTest(pushforward=pushforward):
        with self.assertRaisesRegex(ValueError, 'non-negative multiple'):
          training.rollout_loss(
              self.model,
              self.inputs,
              self.forcings,
              self.rng,
              self.loss,
              self.queries,
              pushforward=pushforward,
          )


class StageConfigTest(absltest.TestCase):

  def test_data_covers_pushforward(self):
    stage = train.StageConfig(
        steps=1, rollout='2h', target_interval='1h', pushforward='3h'
    ).build()
    self.assertEqual(
        stage.timedelta, coordinates.TimeDelta(np.arange(6) * HOUR)
    )
    self.assertEqual(stage.pushforward, 3 * HOUR)

  def test_zero_pushforward_is_unchanged(self):
    default = train.StageConfig(steps=1, rollout='24h', target_interval='6h')
    zero = train.StageConfig(
        steps=1, rollout='24h', target_interval='6h', pushforward='0h'
    )
    self.assertEqual(default.build(), zero.build())

  def test_invalid_pushforward_raises(self):
    for pushforward in ('-2h', '1h'):
      with self.subTest(pushforward=pushforward):
        with self.assertRaisesRegex(ValueError, 'non-negative multiple'):
          train.StageConfig(
              steps=1,
              rollout='4h',
              target_interval='2h',
              pushforward=pushforward,
          )


if __name__ == '__main__':
  jax.config.parse_flags_with_absl()
  absltest.main()
