"""Training of a `Model` on rollouts, by optimizing its parameters.

A training step initializes an ensemble of model states for each sample of a
batch, steps the states forward, observes them at the times of the targets and
scores the observations against the targets with a loss evaluator. The
gradient of the loss with respect to the model's parameters updates them with
an optax optimizer, and an exponential moving average of the parameters is
kept alongside.

Batches are laid out as terrax's data loader loads them, see
`terrax.training.data_loading.DataLoader`, and the loss, keys and moving
average are computed as in `terrax.training.trainer.RolloutTrainer`.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import Any

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import model as model_lib
import numpy as np
import optax
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import module_utils
from terrax.core import transforms
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.training import data_loading
from terrax.training import train_utils

Datasets = dict[str, dict[str, cx.Field]]
LossEvaluator = (
    evaluators.Evaluator
    | evaluators.FlattenedEvaluator
    | evaluators.NestedEvaluators
)
ProcessObservations = Callable[[Datasets], Datasets] | transforms.TransformABC


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainState:
  """Parameters being trained, and the state of their optimization.

  Attributes:
    params: The model's parameters.
    opt_state: State of the optimizer.
    ema_params: Exponential moving average of `params` over training steps.
  """

  params: nnx.State
  opt_state: optax.OptState
  ema_params: nnx.State


TrainStepFn = Callable[
    [TrainState, int | jax.Array, Datasets, Datasets],
    tuple[TrainState, jax.Array],
]


def _vectorized(
    fn: Callable[..., Any], axes: cx.Coordinate
) -> Callable[..., Any]:
  """Returns `fn(model, *args)` mapped over `axes` of the fields in `args`."""
  return module_utils.vectorize_module_fn(
      fn, {}, axes, allow_non_vector_axes=True
  )


def _target_timedelta(
    targets: Datasets, timestep: np.timedelta64
) -> tuple[coordinates.TimeDelta, int]:
  """Returns the timedeltas of `targets` and model steps between them.

  Args:
    targets: Datasets of targets, with a shared `TimeDelta` axis.
    timestep: The model's timestep.

  Returns:
    The shared `TimeDelta` axis and the number of model steps between targets.

  Raises:
    ValueError: If there are no targets, targets do not share one `TimeDelta`
      axis, or targets are
      not evenly spaced by a multiple of `timestep` starting one spacing after
      the initial time.
  """
  fields = jax.tree.leaves(targets, is_leaf=cx.is_field)
  if not fields:
    raise ValueError(
        'There are no targets: the queries select no variables of the inputs.'
    )
  axes = {
      cx.coords.extract(f.coordinate, coordinates.TimeDelta) for f in fields
  }
  if len(axes) != 1:
    raise ValueError(f'Targets must share one TimeDelta axis, got {axes}.')
  (timedelta,) = axes
  deltas = timedelta.deltas
  if not deltas.size:
    raise ValueError('There are no targets: the inputs end at timedelta 0.')
  spacing = deltas[0]
  steps, remainder = divmod(spacing, timestep)
  expected = spacing * np.arange(1, deltas.size + 1)
  if remainder or not np.array_equal(deltas, expected):
    raise ValueError(
        'Targets must be evenly spaced by a multiple of the model timestep'
        f' {timestep}, starting one spacing after the initial time, got'
        f' {deltas}.'
    )
  return timedelta, int(steps)


def _leading(
    tree: Datasets, axis: coordinates.TimeDelta
) -> dict[str, dict[str, cx.Field]]:
  """Returns fields of `tree` with `axis` untagged as their leading axis."""
  return jax.tree.map(
      lambda f: f.order_as(axis, ...).untag(axis), tree, is_leaf=cx.is_field
  )


def rollout_loss(
    model: model_lib.Model,
    inputs: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    loss: LossEvaluator,
    queries_spec: data_specs.QueriesSpec,
    process_observations: ProcessObservations = transforms.Identity(),
) -> jax.Array:
  """Returns the loss of an ensemble rollout of `model` against targets.

  Model states are initialized from the entries of `inputs` up to timedelta 0
  and observed at the timedeltas of the targets, the entries of `inputs` after
  timedelta 0 described by `queries_spec`. The loss of each observation is
  aggregated, and the aggregations of all observations summed, before the
  total loss is evaluated.

  Args:
    model: The model to roll out.
    inputs: Datasets with a `TimeDelta` axis and the batch axis of `rng`.
    forcings: Forcings over the rollout, with the batch axis of `rng`.
    rng: Keys of the ensemble members, with batch and ensemble axes.
    loss: Evaluator of the loss of each observation, given a `timedelta`
      context of the observation's timedelta and a `times` context of all
      target timedeltas.
    queries_spec: Queries of the targets.
    process_observations: Transform of predictions and targets before the
      loss evaluates them, e.g. adding spectral copies of datasets.

  Returns:
    The total loss.
  """
  axes = rng.coordinate
  init = data_loading.sel_init_fields(inputs)
  targets = data_loading.select_query_data(
      data_loading.sel_target_fields(inputs), queries_spec
  )
  timedelta, steps = _target_timedelta(targets, model.timestep)
  context = {'times': timedelta.fields['timedelta']}

  def advance(model, state, forcings):
    for _ in range(steps):
      state = model.step(state, forcings)
    return state

  initial_state = _vectorized(lambda m, *args: m.initial_state(*args), axes)
  advance = _vectorized(advance, axes)
  observe = _vectorized(lambda m, *args: m.observe(*args), axes)

  # Returns `Any` observations: whether they are flat or nested datasets
  # depends on `process_observations` and the type of `loss`.
  def observe_step(model, state, targets_slice) -> tuple[Any, Any, Any]:
    state = advance(model, state, forcings)
    queries = data_specs.construct_query(targets_slice, queries_spec)
    prediction = observe(model, state, queries, forcings)
    target = data_loading.select_targets(targets_slice, queries_spec)
    return state, process_observations(prediction), process_observations(target)

  def scan_body(model, carry, xs):
    state, agg_states = carry
    targets_slice, timedelta_slice = xs
    state, prediction, target = observe_step(model, state, targets_slice)
    evaluator = loss.with_context(context | {'timedelta': timedelta_slice})
    update = evaluator.evaluate(prediction, target)
    agg_states = jax.tree.map(
        lambda a, b: a + b,
        agg_states,
        update,
        is_leaf=lambda x: isinstance(x, aggregation.AggregationState),
    )
    return (state, agg_states), None

  state = initial_state(model, init, forcings, rng)
  first_targets = jax.tree.map(
      lambda f: f.isel({'timedelta': 0}), targets, is_leaf=cx.is_field
  )
  _, prediction, target = nnx.eval_shape(
      observe_step, model, state, first_targets
  )
  agg_states = loss.zeros_aggregation_states(prediction, target)
  xs = (
      _leading(targets, timedelta),
      context['times'].order_as(timedelta).untag(timedelta),
  )
  (_, agg_states), _ = nnx.scan(
      scan_body, in_axes=(None, nnx.Carry, 0), out_axes=(nnx.Carry, 0)
  )(model, (state, agg_states), xs)
  return jnp.asarray(loss.evaluate_total({}, {}, agg_states).data)


@dataclasses.dataclass(frozen=True)
class Trainer:
  """Trains the parameters of a `Model` on ensemble rollouts.

  Attributes:
    optimizer: Optimizer of the model's parameters.
    loss: Evaluator of the loss of each observation, see `rollout_loss`.
    queries_spec: Queries of the targets.
    ensemble_axis: Axis of the ensemble members of each sample.
    ema_num_steps: Number of training steps the moving average of parameters
      is averaged over, as the span of an exponential moving average.
    random_process_rng_seed: Seed of the keys of the ensemble members.
    process_observations: Transform of predictions and targets before the
      loss evaluates them, see `rollout_loss`.
  """

  optimizer: optax.GradientTransformation
  loss: LossEvaluator
  queries_spec: data_specs.QueriesSpec
  ensemble_axis: cx.SizedAxis
  ema_num_steps: int
  random_process_rng_seed: int = 0
  process_observations: ProcessObservations = dataclasses.field(
      default_factory=transforms.Identity
  )

  def __post_init__(self):
    if self.ema_num_steps < 1:
      raise ValueError(
          f'ema_num_steps must be at least 1, got {self.ema_num_steps}.'
      )

  def init(self, model: model_lib.Model) -> TrainState:
    """Returns the state of training starting from the parameters of `model`."""
    params = nnx.state(model, nnx.Param)
    return TrainState(params, self.optimizer.init(params), params)

  def _rng(self, batch_axis: cx.Coordinate, step: jax.Array) -> cx.Field:
    keys = train_utils.batch_and_ensemble_parallel_rng_key(
        batch_size=batch_axis.shape[0],
        ensemble_size=self.ensemble_axis.size,
        # Typed as ints, but traced steps are folded into the keys the same way.
        seeds=(self.random_process_rng_seed, step),  # pyrefly: ignore[bad-argument-type]
        mesh=None,
    )
    return cx.field(keys, batch_axis, self.ensemble_axis)

  def train_step_fn(self, model: model_lib.Model) -> TrainStepFn:
    """Returns a jitted function taking one optimizer step on `model`.

    The function takes the training state, the index of the step, from which
    the keys of the ensemble are drawn, and the inputs and forcings of a batch,
    see `rollout_loss`, with a batch axis named `batch`. It returns the
    training state after the step and the loss before it.

    Args:
      model: Model whose parameters are trained. Its parameters are replaced by
        those of the training state, and its other variables are held at their
        values when this is called.
    """
    graphdef, _, non_params = nnx.split(model, nnx.Param, ...)
    decay = 1 - 2 / (self.ema_num_steps + 1)

    # `non_params` is an argument rather than a closure, so that its arrays
    # are not compiled into the function as constants.
    @jax.jit
    def jitted_step(state, step, inputs, forcings, non_params):
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      rng = self._rng(field.axes['batch'], step)

      def loss_fn(params):
        model = nnx.merge(graphdef, params, non_params, copy=True)
        return rollout_loss(
            model,
            inputs,
            forcings,
            rng,
            self.loss,
            self.queries_spec,
            self.process_observations,
        )

      loss, grads = jax.value_and_grad(loss_fn)(state.params)
      updates, opt_state = self.optimizer.update(
          grads, state.opt_state, state.params
      )
      params = optax.apply_updates(state.params, updates)
      ema_params = jax.tree.map(
          lambda e, p: decay * e + (1 - decay) * p, state.ema_params, params
      )
      # optax types the updated params as a generic pytree of `params`' type.
      return TrainState(params, opt_state, ema_params), loss  # pyrefly: ignore[bad-argument-type]

    def train_step(state, step, inputs, forcings):
      return jitted_step(state, step, inputs, forcings, non_params)

    return train_step
