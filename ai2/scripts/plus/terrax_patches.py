# Copied from ai2/ngcm_tools/ngcm_tools/terrax_patches.py in PR #27
# (ai2-atmosphere-training), the baseline demo training, importing siblings
# in place of ngcm_tools. Import it from ngcm_tools once that merges.
"""Changes to terrax that our training needs and the pinned terrax lacks.

The submodule under external/terrax may only point at commits on the terrax
fork's main, and changes to terrax go upstream, so a change upstream has not
taken yet is made here, at runtime, by replacing a terrax function.

`use_batch_outer_vmap()` makes `RolloutTrainer` vectorize its rollout model over
the ensemble first and the batch around it, so the batch axis, which data
parallelism splits across devices, is the outer vmap. Batching rules that fold
several vmapped axes into one (e.g. convolutions) put the outer axis first in
the folded one. With the batch outer, XLA can keep it split; with the ensemble
outer (terrax's order), it all-gathers the batch around every level convolution
of the TL63 demo config. The model's state and the loss are the same up to
floating-point reordering, and checkpoints are unaffected.

Each replaced function is checked against a hash of the source it was written
for: if terrax changes it, the patch refuses to apply rather than overwrite the
change. If the change is upstream, remove its patch.

Depends only on terrax.
"""

import hashlib
import inspect
import textwrap

import coordax as cx
from terrax.core import api
from terrax.core import typing
from terrax.training import trainer

# the sha256 of `trainer.RolloutTrainer._initialize_vectorized_model`'s source,
# dedented, at the terrax commit this patch was written for
# (neuralgcm/terrax@ac20dde, the batch inside the ensemble)
INITIALIZE_VECTORIZED_MODEL_SHA256 = (
    'c24cfe5199bfce8a584c29db610847233ed31bd3bce1934cdb85845366a61e31'
)


def source_sha256(function) -> str:
  """The sha256 of `function`'s source, dedented."""
  source = textwrap.dedent(inspect.getsource(function))
  return hashlib.sha256(source.encode()).hexdigest()


def _initialize_vectorized_model_batch_outer(
    self,
    model: api.Model,
    rng,
    init_slice,
    dynamic_data,
    batch_axis: cx.SizedAxis,
    ensemble_axis: cx.SizedAxis,
) -> api.Model:
  """Initializes a model vectorized over the ensemble, then the batch around it."""
  del self  # unused, as in terrax's
  e_model = model.to_vectorized({typing.SimulationVariable: ensemble_axis})
  be_model = e_model.to_vectorized({
      typing.SimulationVariable: batch_axis,
      typing.DynamicInput: batch_axis,
  })
  be_model.update_dynamic_inputs(dynamic_data)
  be_model.initialize_random_processes(rng)
  be_model.assimilate(init_slice)
  return be_model


def use_batch_outer_vmap() -> None:
  """Makes `RolloutTrainer` vectorize its rollouts with the batch outermost.

  Raises:
    RuntimeError: terrax's `_initialize_vectorized_model` is not the one this
      patch replaces.
  """
  current = trainer.RolloutTrainer._initialize_vectorized_model  # pylint: disable=protected-access
  if current is _initialize_vectorized_model_batch_outer:
    return
  found = source_sha256(current)
  if found != INITIALIZE_VECTORIZED_MODEL_SHA256:
    raise RuntimeError(
        'terrax.training.trainer.RolloutTrainer._initialize_vectorized_model'
        f' has changed (source sha256 {found}, expected'
        f' {INITIALIZE_VECTORIZED_MODEL_SHA256}): check whether terrax now'
        ' vectorizes the batch outside the ensemble, and drop or update'
        ' ngcm_tools.terrax_patches.use_batch_outer_vmap'
    )
  trainer.RolloutTrainer._initialize_vectorized_model = (  # pylint: disable=protected-access
      _initialize_vectorized_model_batch_outer
  )
