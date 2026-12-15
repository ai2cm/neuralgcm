"""Tests that models and losses transform by matrix products, not FFTs."""

from unittest import mock

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
from neuralgcm.plus import terrax_model
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import numpy as np
import optax
from terrax.core import coordinates


def _primitives(jaxpr) -> set[str]:
  """Returns the names of the primitives of `jaxpr` and its sub-programs."""
  names = set()
  for eqn in jaxpr.eqns:
    names.add(eqn.primitive.name)
    for param in eqn.params.values():
      for sub in param if isinstance(param, (tuple, list)) else (param,):
        # Sub-programs are closed or open, depending on the primitive.
        sub = getattr(sub, 'jaxpr', sub)
        if hasattr(sub, 'eqns'):
          names |= _primitives(sub)
  return names


class FourierMethodTest(absltest.TestCase):

  def test_train_step_on_gpu_has_no_fft(self):
    # On a GPU without spatial sharding, dinosaur's spherical harmonics
    # default to FFTs, which XLA cannot partition over the devices of a mesh.
    # Dinosaur chooses when a transform is first traced, so the backend is
    # patched while the model is built and its training step traced.
    with mock.patch.object(jax, 'default_backend', return_value='gpu'):
      model = training_test_utils.tiny_model()
      reference = training_test_utils.rollout_trainer(
          terrax_model.TerraxModel(nnx.clone(model)),
          self.create_tempdir().full_path,
      )
      reference.initialize_experiment()
      train_iter, _, _ = reference.build_train_and_eval_iterators(0)
      inputs, forcings = next(train_iter)
      stage = reference.train_schedule.stages[0]
      trainer = training.Trainer(
          optimizer=optax.sgd(1.0),
          # Typed to allow nested evaluators; this stage's loss is not nested.
          loss=stage.loss,  # pyrefly: ignore[bad-argument-type]
          queries_spec=stage.queries_spec,
          ensemble_axis=training_test_utils.ENSEMBLE,
          ema_num_steps=1,
      )
      jaxpr = jax.make_jaxpr(trainer.train_step_fn(model))(
          trainer.init(model), 0, inputs, forcings
      )
    primitives = _primitives(jaxpr.jaxpr)
    # The step does transform, by the matrix products of `dot_general`.
    self.assertIn('dot_general', primitives)
    # An FFT is the `fft` primitive.
    self.assertNotIn('fft', primitives)

  def test_spectral_targets_on_gpu_have_no_fft(self):
    loss = train.LossConfig(
        targets={'era5:pressure': train.TargetsConfig({'temperature': 1.0})},
        spectral=True,
    )
    grid = coordinates.LonLatGrid.TL31()

    def spectral_targets(values):
      observations = {'era5:pressure': {'temperature': cx.field(values, grid)}}
      # Terrax types transforms on a dict of fields, but this one is a
      # `NestedTransform`, which takes and returns fields nested by dataset.
      processed = process(observations)  # pyrefly: ignore[bad-argument-type]
      return jax.tree.leaves(processed)

    with mock.patch.object(jax, 'default_backend', return_value='gpu'):
      process = loss.process_observations()
      jaxpr = jax.make_jaxpr(spectral_targets)(np.zeros(grid.shape))
    primitives = _primitives(jaxpr.jaxpr)
    self.assertIn('dot_general', primitives)
    self.assertNotIn('fft', primitives)


if __name__ == '__main__':
  absltest.main()
