"""Interface of models that advance an explicit state."""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import Generic, TypeVar

import coordax as cx
from flax import nnx
import numpy as np
from terrax.core import parallelism
from terrax.core import typing

Datasets = dict[str, dict[str, cx.Field]]
# Specs of the variables of datasets, by data key and variable name.
Specs = Mapping[str, Mapping[str, object]]
StateT = TypeVar('StateT')


class ModelABC(nnx.Module, abc.ABC, Generic[StateT]):
  """A model that advances a state passed to it, as training rolls it out.

  Usage::

    state = model.initial_state(inputs, forcings, rng)
    state = model.step(state, forcings)
    observations = model.observe(state, queries, forcings)

  A state is a pytree of arrays that only its model reads. No method changes
  a state it is given, or the model, except where a model documents that it
  does, as `Model` does for normalization statistics during calibration.
  """

  @property
  @abc.abstractmethod
  def timestep(self) -> np.timedelta64:
    """Interval that `step` advances a state by."""

  @property
  @abc.abstractmethod
  def inputs_spec(self) -> Specs:
    """Specs of the inputs that `initial_state` reads."""

  @property
  @abc.abstractmethod
  def forcings_spec(self) -> Specs:
    """Specs of the forcings that the model reads."""

  @property
  @abc.abstractmethod
  def initial_forcings_spec(self) -> Specs:
    """Specs of the forcings that `initial_state` reads.

    These are among `forcings_spec`. A model coupling this one to others
    initializes the models that supply these forcings first.
    """

  @property
  @abc.abstractmethod
  def observation_forcings_spec(self) -> Mapping[str, Specs]:
    """Specs of the forcings that `observe` reads, by data key of the query.

    The keys are the data keys that `observe` answers for training targets.
    A model coupling this one to others sends each query to the model with
    its data key, so these keys must differ between coupled models, and
    observes a model once the forcings of the query are supplied.
    """

  @abc.abstractmethod
  def initial_state(
      self, inputs: Datasets, forcings: Datasets, rng: cx.Field
  ) -> StateT:
    """Returns the initial state.

    Args:
      inputs: Input datasets at the initial time.
      forcings: Forcings at the initial time.
      rng: Key for the model's random processes.
    """

  @abc.abstractmethod
  def step(self, state: StateT, forcings: Datasets) -> StateT:
    """Returns `state` advanced by one `timestep`.

    Args:
      state: State to advance.
      forcings: Forcings covering the timestep.
    """

  @abc.abstractmethod
  def observe(
      self, state: StateT, queries: typing.Queries, forcings: Datasets
  ) -> typing.Observation:
    """Returns observations of `state`, keyed like `queries`.

    Args:
      state: State to observe.
      queries: Queries by data key.
      forcings: Forcings at the time of `state`.
    """

  @abc.abstractmethod
  def shard_state(self, state: StateT, mesh: parallelism.Mesh) -> StateT:
    """Returns `state` with the sharding that `mesh` constrains it to.

    Rollouts constrain every state between steps, so that states stay sharded
    over the devices of `mesh` from one step to the next.

    Args:
      state: State with the batch and ensemble axes of a rollout.
      mesh: Mesh of the rollout, with a 'horizontal' field partition schema.
    """
