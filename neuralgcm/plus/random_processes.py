"""Random processes whose state the model holds.

A model samples its random processes and passes the samples to its components
in the context of their inputs, see `terrax.core.contexts`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeVar, final

import coordax as cx
from flax import nnx
import jax
from terrax.core import functional_api
from terrax.core import random_processes

T = TypeVar('T')


@final
class RandomProcess(nnx.Module):
  """A random process and the coordinate its samples are evaluated on.

  The caller holds the state, advances it once per physics step and passes
  the sample to the components that read it, in the context of their inputs.
  """

  def __init__(
      self,
      process: random_processes.FunctionalVectorizedGaussianRandomField,
      coord: cx.Coordinate,
  ):
    functional_api.check_holds_no_state(process, 'Random process')
    self.process = process
    self.coord = coord

  def initial_state(
      self, rng: cx.Field
  ) -> random_processes.VectorizedRandomFieldState:
    """Returns the state of an unconditional sample from `rng`."""
    return self.process.initial_state(rng)

  def advanced_state(
      self, state: random_processes.VectorizedRandomFieldState
  ) -> random_processes.VectorizedRandomFieldState:
    """Returns `state` advanced by one step of the process."""
    return self.process.advanced_state(state)

  def value(
      self, state: random_processes.VectorizedRandomFieldState
  ) -> cx.Field:
    """Returns the sample of `state` on `coord`."""
    return self.process.values_of_state(state, self.coord)

  def sample_shape(self) -> cx.Field:
    """Returns the shape of samples, as a `jax.ShapeDtypeStruct` field."""
    return jax.eval_shape(
        lambda key: self.value(self.initial_state(cx.field(key))),
        jax.random.key(0),
    )


def in_order(values: Mapping[str, T], names: Sequence[str]) -> dict[str, T]:
  """Returns the `values` of `names`, in the order of `names`.

  A module that reads a dict it holds in the order given to it keeps the
  names beside it and reads it with this function: `nnx` rebuilds the dicts
  of a module in the order of their sorted keys inside its transforms.
  """
  return {name: values[name] for name in names}


def initial_random_states(
    processes: Mapping[str, RandomProcess], rng: cx.Field | None
) -> dict[str, random_processes.VectorizedRandomFieldState]:
  """Returns the states of unconditional samples of `processes`.

  Args:
    processes: Random processes of one component, by name.
    rng: Key split across the processes in order, as
      `terrax.core.api.Model.initialize_random_processes` does. May be None
      if there are none.
  """
  if not processes:
    return {}
  if rng is None:
    raise ValueError(
        f'Random processes {sorted(processes)} need an rng to initialize them.'
    )
  n = len(processes)
  keys = cx.cmap(lambda k: tuple(jax.random.split(k, n)))(rng)
  return {
      name: process.initial_state(key)
      for (name, process), key in zip(processes.items(), keys)
  }
