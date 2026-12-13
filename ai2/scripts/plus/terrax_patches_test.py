# Copied from ai2/ngcm_tools/ngcm_tools/terrax_patches_test.py in PR #27
# (ai2-atmosphere-training), the baseline demo training, importing siblings
# in place of ngcm_tools. Import it from ngcm_tools once that merges.
"""Tests of the terrax changes `terrax_patches` makes, and of one it no longer needs."""

import dataclasses
from unittest import mock

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import terrax_patches
import numpy as np
from terrax.core import coordinates
from terrax.core import typing
from terrax.toy_model_examples import lorenz96
from terrax.training import train_utils
from terrax.training import trainer

_BATCH = cx.SizedAxis('batch', 3)
_ENSEMBLE = cx.SizedAxis('ensemble', 2)


def _vectorized_model(initialize):
  """A Lorenz-96 model vectorized and initialized by `initialize`."""
  k = cx.LabeledAxis('k', np.arange(8))
  model = lorenz96.Lorenz96(k_axis=k, dt=0.01, forcing=nnx.Param(10.0))
  timedelta = coordinates.TimeDelta(np.zeros(1, 'timedelta64[s]'))
  x = np.random.default_rng(0).normal(size=(_BATCH.size, 1, 8))
  t0 = jdt.Datetime.from_isoformat('2000-01-01')[None]
  times = jax.tree.map(lambda a: jnp.broadcast_to(a, (_BATCH.size, 1)), t0)
  init_slice = {
      'slow': {
          'x': cx.field(x.astype(np.float32), _BATCH, timedelta, k),
          'time': cx.field(times, _BATCH, timedelta),
      }
  }
  rng = cx.field(
      train_utils.batch_and_ensemble_parallel_rng_key(
          _BATCH.size, _ENSEMBLE.size, (0,), None
      ),
      _BATCH,
      _ENSEMBLE,
  )
  return initialize(None, model, rng, init_slice, {}, _BATCH, _ENSEMBLE)


def _prognostic_x(model) -> cx.Field:
  """The Lorenz-96 state `x` of `model`, the one prognostic field along k."""
  fields = jax.tree.leaves(
      nnx.state(model, typing.Prognostic),
      is_leaf=lambda leaf: isinstance(leaf, cx.Field),
  )
  [x] = [f for f in fields if isinstance(f, cx.Field) and 'k' in f.dims]
  return x


class BatchOuterVmapTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    # restored after the test
    self.enter_context(
        mock.patch.object(
            trainer.RolloutTrainer,
            '_initialize_vectorized_model',
            trainer.RolloutTrainer._initialize_vectorized_model,
        )
    )

  def test_pinned_terrax_has_the_function_the_patch_replaces(self):
    # fails when the terrax submodule's function changes: check the patch
    self.assertEqual(
        terrax_patches.source_sha256(
            trainer.RolloutTrainer._initialize_vectorized_model
        ),
        terrax_patches.INITIALIZE_VECTORIZED_MODEL_SHA256,
    )

  def test_puts_the_batch_outside_the_ensemble_with_the_same_state(self):
    terrax_order = _vectorized_model(
        trainer.RolloutTrainer._initialize_vectorized_model
    )
    terrax_patches.use_batch_outer_vmap()
    patched = _vectorized_model(
        trainer.RolloutTrainer._initialize_vectorized_model
    )
    for model in (terrax_order, patched):
      model.advance()
    self.assertEqual(
        _prognostic_x(terrax_order).dims[:2], ('ensemble', 'batch')
    )
    self.assertEqual(_prognostic_x(patched).dims, ('batch', 'ensemble', 'k'))
    np.testing.assert_allclose(
        _prognostic_x(patched).data,
        _prognostic_x(terrax_order).order_as('batch', 'ensemble', 'k').data,
        rtol=1e-6,
    )

  def test_applying_twice_is_applying_once(self):
    terrax_patches.use_batch_outer_vmap()
    terrax_patches.use_batch_outer_vmap()
    self.assertIs(
        trainer.RolloutTrainer._initialize_vectorized_model,
        terrax_patches._initialize_vectorized_model_batch_outer,
    )

  def test_refuses_a_changed_function(self):
    def changed(self, *args):
      del self, args

    trainer.RolloutTrainer._initialize_vectorized_model = changed
    with self.assertRaisesRegex(RuntimeError, 'has changed'):
      terrax_patches.use_batch_outer_vmap()
    self.assertIs(trainer.RolloutTrainer._initialize_vectorized_model, changed)


@dataclasses.dataclass(frozen=True)
class _Device:
  platform: str
  coords: tuple[int, int, int]


def _devices(platform: str, count: int) -> list[_Device]:
  return [_Device(platform, (0, 0, i)) for i in range(count)]


class TpuPhysicalMeshShapeTest(absltest.TestCase):
  """GPUs are not a TPU torus: fixed upstream (neuralgcm/terrax@88363ae).

  jax gives CUDA devices a coords attribute; terrax before that commit read two
  GPUs as a 1x1x2 torus, for which create_spmd_mesh has no layout, so any
  ensemble_shards > 1 raised KeyError. Kept as a check of the pinned terrax.
  """

  def test_gpus_are_not_read_as_a_tpu_torus(self):
    with mock.patch.object(jax, 'devices', return_value=_devices('gpu', 2)):
      self.assertIsNone(train_utils.get_tpu_physical_mesh_shape())

  def test_tpus_are_still_read_as_a_torus(self):
    with mock.patch.object(jax, 'devices', return_value=_devices('tpu', 4)):
      self.assertEqual(train_utils.get_tpu_physical_mesh_shape(), (1, 1, 4))


if __name__ == '__main__':
  absltest.main()
