"""Optimizer variants for neuralgcm's training configs.

`scale_by_adam_with_clipping` keeps Adam's state structure: a run that changes
its optimizer partway, from a checkpoint, restores the optimizer state saved
there, so the new optimizer must have the same state tree. Prepending
`optax.clip_by_global_norm` to an `optax.chain` adds a state entry and shifts
the others; this clips inside Adam instead.

`muon` is optax's Muon for neuralgcm's models: Muon for the weight matrices of
dense and convolutional layers, Adam for everything else. Its state differs
from Adam's, so a run uses it from the start.

`with_final_linear_decay` ends a learning-rate schedule with a linear decay to
0. It changes only the schedule, not the state, so a run resumed from a
checkpoint can switch it on.

Each depends only on jax and optax.
"""

from typing import Any

import jax
import optax


def scale_by_adam_with_clipping(
    max_norm: float, **adam_kwargs: Any
) -> optax.GradientTransformation:
  """`optax.scale_by_adam(**adam_kwargs)` of gradients clipped to `max_norm`.

  Gradients whose global norm exceeds `max_norm` are scaled down to it before
  they enter Adam's moments, as `optax.chain(optax.clip_by_global_norm(max_norm),
  optax.scale_by_adam(...))` does, but the state is `scale_by_adam`'s, so a
  checkpoint saved with plain `scale_by_adam` restores into it.
  """
  adam = optax.scale_by_adam(**adam_kwargs)

  def update(updates, state, params=None):
    norm = optax.global_norm(updates)
    scale = jax.numpy.minimum(1.0, max_norm / (norm + 1e-12))
    clipped = jax.tree.map(lambda g: (g * scale).astype(g.dtype), updates)
    return adam.update(clipped, state, params)

  return optax.GradientTransformation(adam.init, update)


def with_final_linear_decay(
    schedule: optax.Schedule, start: int, end: int
) -> optax.Schedule:
  """`schedule` to step `start`, then linear to 0 at `end`, and 0 after.

  The decay starts from `schedule`'s value at `start`. The schedule is a
  function of the step count that the optimizer's state already holds
  (`optax.scale_by_schedule`'s count), so the state is the same with or without
  the decay.
  """
  if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end):
    raise ValueError(
        'the final decay needs integer steps with 0 <= start < end, got'
        f' {start=}, {end=}'
    )
  decay = optax.linear_schedule(
      init_value=float(schedule(start)),
      end_value=0.0,
      transition_steps=end - start,
  )
  return optax.join_schedules([schedule, decay], [start])


# a kernel with a side shorter than this stays on Adam: orthogonalizing a 2x8
# or 384x7 matrix makes little sense
MIN_MUON_SIDE = 16


def muon_dimension_numbers(params: Any) -> Any:
  """Which of `params` Muon updates, as `optax.contrib.muon` takes it.

  The result is `optax.contrib.muon`'s `muon_weight_dimension_numbers`. Kernels
  get Muon when their matrix has both sides at least `MIN_MUON_SIDE`: dense
  kernels (in, out), and convolution kernels (width, in, out) flattened to
  (width * in, out). Every other parameter (biases, embeddings, orography
  corrections, random-process scalars, small kernels) gets None, which sends it
  to Adam. optax's default rule, Muon for every 2-D parameter, would instead
  put neuralgcm's 2-D orography corrections, CNN biases (64, 1) and correlation
  scalars (20, 1) on Muon and its 3-D convolution kernels on Adam.
  """

  def numbers(path, x):
    if 'kernel' not in jax.tree_util.keystr(path):
      return None
    if x.ndim == 2 and min(x.shape) >= MIN_MUON_SIDE:
      return optax.contrib.MuonDimensionNumbers(reduction_axis=0, output_axis=1)
    if (
        x.ndim == 3
        and min(x.shape[0] * x.shape[1], x.shape[2]) >= MIN_MUON_SIDE
    ):
      return optax.contrib.MuonDimensionNumbers(
          reduction_axis=(0, 1), output_axis=2
      )
    return None

  return jax.tree_util.tree_map_with_path(numbers, params)


def muon(
    learning_rate: optax.ScalarOrSchedule,
    adam_learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
  """`optax.contrib.muon` with `muon_dimension_numbers`, Adam for the rest.

  The other parameters get Adam with `b1`, `b2` and `eps`. Muon's updates are
  scaled to Adam's typical size (`consistent_rms=0.2`, as Liu et al. 2025,
  arXiv:2502.16982, match AdamW), so `learning_rate` is on Adam's scale. optax
  applies one `nesterov` and one `eps` to both groups; they are set to keep the
  Adam group plain Adam (no Nesterov momentum, `eps` as given). No weight
  decay.
  """
  return optax.contrib.muon(
      learning_rate=learning_rate,
      adam_learning_rate=adam_learning_rate,
      beta=0.95,
      ns_steps=5,
      eps=eps,
      nesterov=False,
      adam_b1=b1,
      adam_b2=b2,
      muon_weight_dimension_numbers=muon_dimension_numbers,
      consistent_rms=0.2,
  )
