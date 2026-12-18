"""Muon for the parameters of `neuralgcm.plus` models.

`muon` is optax's Muon (`optax.contrib.muon`) for the weight matrices of dense
and convolutional layers, with Adam for every other parameter, as Ai2's
training of NeuralGCM's demo model with terrax configures it.
"""

from __future__ import annotations

from typing import Any

import jax
import optax

# A kernel with a side shorter than this stays on Adam: orthogonalizing a 2x8
# or 384x7 matrix makes little sense.
MIN_MUON_SIDE = 16


def muon_dimension_numbers(params: Any) -> Any:
  """Returns which of `params` Muon updates, as `optax.contrib.muon` takes it.

  Kernels get Muon when their matrix has both sides at least `MIN_MUON_SIDE`:
  dense kernels (in, out), and convolution kernels (width, in, out) flattened
  to (width * in, out). Every other parameter (biases, learned surface
  features, orography corrections, random-process scalars, small kernels)
  gets None, which sends it to Adam. optax's default rule, Muon for every 2-D
  parameter, would instead put 2-D orography corrections, CNN biases (64, 1)
  and correlation scalars (20, 1) on Muon, and 3-D convolution kernels on
  Adam.

  Args:
    params: Parameters, such as `nnx.state(model, nnx.Param)`, whose kernels
      have `kernel` in their path.

  Returns:
    A tree like `params` of `optax.contrib.MuonDimensionNumbers` or None.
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
    b1: float,
    b2: float,
    eps: float,
) -> optax.GradientTransformation:
  """Returns Muon for the kernels of `muon_dimension_numbers`, Adam otherwise.

  The other parameters get Adam with `b1`, `b2` and `eps`. Muon's updates are
  scaled to Adam's typical size (`consistent_rms=0.2`, as Liu et al. 2025,
  arXiv:2502.16982, match AdamW), so `learning_rate` is on Adam's scale. optax
  applies one `nesterov` and one `eps` to both groups; they are set to keep the
  Adam group plain Adam (no Nesterov momentum, `eps` as given). There is no
  weight decay.

  Args:
    learning_rate: Learning rate of the Muon group.
    adam_learning_rate: Learning rate of the Adam group.
    b1: Decay rate of Adam's moving average of gradients.
    b2: Decay rate of Adam's moving average of squared gradients.
    eps: Term added to Adam's denominator for numerical stability.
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
