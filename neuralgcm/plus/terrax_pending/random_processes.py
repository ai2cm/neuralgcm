"""Random fields whose state the caller holds, pending in ai2cm/terrax#9.

That pull request gives terrax's `VectorizedGaussianRandomField` a stateless
parent. Until terrax has it, the class here takes the stateless parts of a
terrax field and copies the methods that take and return the state, with the
sampling they use. Unlike the parent in that pull request, it is built from a
terrax field; only `with_range_of_scales` and the methods of the state are
shared with it. Delete this module and use `terrax.core.random_processes`
once terrax has the parent.
"""

import dataclasses
from typing import final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from terrax.core import random_processes

# terrax's private derivation of the key of a step, shared rather than copied.
_advance_prng_key = random_processes._advance_prng_key  # pylint: disable=protected-access


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class VectorizedRandomFieldState:
  """State of a `FunctionalVectorizedGaussianRandomField`, held by the caller.

  Attributes:
    state_rng: The key that the draws of `advanced_state` derive from.
    rng_step: The number of times the state has been advanced.
    core: The modal values of the fields.
  """

  state_rng: cx.Field
  rng_step: cx.Field
  core: cx.Field


@final
class FunctionalVectorizedGaussianRandomField(nnx.Module):
  """Vectorized Gaussian random fields whose state is held by the caller.

  Holds the parameters and the sampler of a terrax
  `VectorizedGaussianRandomField`, and none of its state variables.
  """

  def __init__(self, field: random_processes.VectorizedGaussianRandomField):
    """Takes the parts of `field` that are not state.

    Args:
      field: A terrax field, whose state variables are left behind.
    """
    self.n_fields = field.n_fields
    self.axis = field.axis
    self.ylm_map = field.ylm_map
    self.batch_grf_core = field.batch_grf_core
    self.samplers = field.samplers

  @classmethod
  def with_range_of_scales(
      cls, **kwargs
  ) -> 'FunctionalVectorizedGaussianRandomField':
    """Returns fields of `VectorizedGaussianRandomField.with_range_of_scales`.

    Args:
      **kwargs: Arguments of the terrax constructor, other than `rngs`. Its
        `tag` only labels the state variables, which are left behind.
    """
    # The terrax constructor draws from `rngs` only for the initial state,
    # which is left behind.
    return cls(
        random_processes.VectorizedGaussianRandomField.with_range_of_scales(
            **kwargs, rngs=nnx.Rngs(0)
        )
    )

  @property
  def sampler(self) -> random_processes.Sampler:
    return self.samplers['modal_normal']

  def _sample_core(self, rng: cx.Field) -> cx.Field:
    """Samples the core state of a collection of gaussian random fields."""
    # Draw from sampler outside vmap to handle stateful samplers correctly.
    draws = self.sampler.draw(rng)
    # Apply per-field GRF sigma weighting inside vmap.
    sample_single = lambda grf, draw: grf.sample_core_from_draw(draw)
    sample_collection = nnx.vmap(sample_single, in_axes=(0, 0))
    return cx.cmap(sample_collection, vmap=nnx.vmap, out_axes='leading')(
        self.batch_grf_core,
        draws.untag(self.axis, self.batch_grf_core.core_grid),
    ).tag(self.axis, self.batch_grf_core.core_grid)

  def initial_state(self, rng: cx.Field) -> VectorizedRandomFieldState:
    """Returns an unconditional sample from the process as a state.

    Draws from `self.sampler`, so the module is left unchanged only when the
    sampler holds no state (as `DistributionSampler` does).

    Args:
      rng: The key to sample with.
    """
    k, next_rng = cx.cmap(lambda k: tuple(jax.random.split(k, 2)))(rng)
    return VectorizedRandomFieldState(
        state_rng=next_rng,
        rng_step=cx.field(jnp.zeros(k.shape, jnp.uint32), k.coordinate),
        core=self._sample_core(k),
    )

  def advanced_state(
      self, state: VectorizedRandomFieldState
  ) -> VectorizedRandomFieldState:
    """Returns `state` advanced by one step of the process.

    Draws from `self.sampler`, so the module is left unchanged only when the
    sampler holds no state (as `DistributionSampler` does).

    Args:
      state: The state to advance.
    """
    rng, step = state.state_rng, state.rng_step
    draw_rng = cx.cmap(_advance_prng_key)(rng, step)
    # Draw from sampler outside vmap to handle stateful samplers correctly.
    draws = self.sampler.draw(draw_rng)
    # Apply per-field AR(1) dynamics inside vmap.
    advance_single = lambda grf, core, draw: grf.advance_core_from_draw(
        core, draw
    )
    advance_collection = nnx.vmap(advance_single, in_axes=(0, 0, 0))
    next_core = cx.cmap(advance_collection, vmap=nnx.vmap, out_axes='leading')(
        self.batch_grf_core,
        state.core.untag(self.axis, self.batch_grf_core.core_grid),
        draws.untag(self.axis, self.batch_grf_core.core_grid),
    ).tag(self.axis, self.batch_grf_core.core_grid)
    return VectorizedRandomFieldState(
        state_rng=rng, rng_step=step + 1, core=next_core
    )

  def values_of_state(
      self,
      state: VectorizedRandomFieldState,
      coord: cx.Coordinate | None = None,
  ) -> cx.Field:
    """Returns the values of `state` evaluated on `coord`.

    Args:
      state: The state to evaluate.
      coord: The modal or nodal grid of the process. Defaults to the nodal
        grid.
    """
    if coord is None:
      coord = self.ylm_map.lon_lat_grid
    if coord == self.ylm_map.ylm_grid:
      return state.core
    elif coord == self.ylm_map.lon_lat_grid:
      return self.ylm_map.to_nodal(state.core)
    else:
      raise ValueError(
          f'Interpolation is not supported yet, requested {coord=} '
          f'but the process is defined on {self.ylm_map.lon_lat_grid=}'
      )
