"""Tests that models and losses transform by matrix products, not FFTs."""

from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
from neuralgcm.plus import terrax_model
from neuralgcm.plus import train
from neuralgcm.plus import training
from neuralgcm.plus import training_test_utils
import optax
from terrax.core import transforms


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

  def test_spectral_loss_transforms_by_matrix_products(self):
    loss = train.LossConfig(
        targets={'era5:pressure': train.TargetsConfig({'temperature': 1.0})},
        spectral=True,
    )
    to_modal = [
        module
        for _, module in nnx.iter_graph(loss.process_observations())
        if isinstance(module, transforms.ToModal)
    ]
    self.assertNotEmpty(to_modal)
    for module in to_modal:
      self.assertEqual(module.ylm_map.fourier_method, 'matmul')


if __name__ == '__main__':
  absltest.main()
