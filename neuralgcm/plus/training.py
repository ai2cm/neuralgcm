"""Training of a model on rollouts, by optimizing its parameters.

A training step initializes an ensemble of model states for each sample of a
batch, steps the states forward, observes them at the times of the targets and
scores the observations against the targets with a loss evaluator. The
gradient of the loss with respect to the model's parameters updates them with
an optax optimizer, and an exponential moving average of the parameters is
kept alongside.

Batches are laid out as terrax's data loader loads them, see
`terrax.training.data_loading.DataLoader`, and the loss, keys and moving
average are computed as in `terrax.training.trainer.RolloutTrainer`, as are
the sharding of rollouts over a training mesh and their rematerialization.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
from typing import Any, Literal, get_args

import coordax as cx
from flax import nnx
import jax
from jax import checkpoint_policies
from jax.ad_checkpoint import checkpoint_name  # pylint: disable=g-importing-member
import jax.numpy as jnp
from neuralgcm.plus import model_api
import numpy as np
import optax
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import module_utils
from terrax.core import parallelism
from terrax.core import transforms
from terrax.metrics import aggregation
from terrax.metrics import evaluators
from terrax.training import data_loading
from terrax.training import train_utils
from terrax.training import trainer as terrax_trainer

Datasets = model_api.Datasets
LossEvaluator = (
    evaluators.Evaluator
    | evaluators.FlattenedEvaluator
    | evaluators.NestedEvaluators
)
ProcessObservations = Callable[[Datasets], Datasets] | transforms.TransformABC
# Evaluators of each type nest their aggregation states differently.
AggregationStates = Any
# Policies of rematerialization, see `RematConfig`.
RematPolicy = Literal['remat', 'offload']


@dataclasses.dataclass(frozen=True)
class RematConfig:
  """Rematerialization of rollouts, which saves memory in the backward pass.

  The gradient of the loss is computed by a backward pass through the rollout,
  which needs the intermediate values of every model step, observation and
  processing of the forward pass. Keeping them all takes memory that grows
  with the length of the rollout.

  Rematerialization keeps only the inputs of a part of the rollout in the
  forward pass, and computes its intermediate values again when the backward
  pass reaches it, so that only one part's intermediate values are in memory
  at a time. It trades about one more evaluation of the part for that memory,
  and changes results only by rounding.

  Each part of a rollout has one of the policies of terrax's `RematConfig`:

  - Unset: not rematerialized. Its intermediate values are kept in device
    memory, which is fastest.
  - 'remat': rematerialized, as by `jax.checkpoint`.
  - 'offload': rematerialized, except that its outputs are kept for the
    backward pass, in host memory rather than device memory.

  Parameters:
    step_policy: Policy of each model step.
    observe_policy: Policy of each observation of model states.
    process_policy: Policy of each processing of predictions and targets.
  """

  step_policy: RematPolicy | None = None
  observe_policy: RematPolicy | None = None
  process_policy: RematPolicy | None = None

  def __post_init__(self):
    for field in dataclasses.fields(self):
      policy = getattr(self, field.name)
      if policy is not None and policy not in get_args(RematPolicy):
        raise ValueError(
            f'{field.name} must be one of {get_args(RematPolicy)} or unset,'
            f' got {policy!r}.'
        )


def _as_transform(
    process_observations: ProcessObservations | None,
) -> transforms.TransformABC:
  """Returns `process_observations` as a transform, the identity if None."""
  if process_observations is None:
    return transforms.Identity()
  # Transforms are modules, whose state nnx transforms split and merge; other
  # functions are wrapped in one, which holds them as static data.
  if isinstance(process_observations, transforms.TransformABC):
    return process_observations
  return transforms.WrapFn(process_observations)


def _rematerialized(
    fn: Callable[..., Any], policy: RematPolicy | None, name: str
) -> Callable[..., Any]:
  """Returns `fn` with outputs named `name`, rematerialized under `policy`."""

  def named(*args):
    return jax.tree.map(lambda x: checkpoint_name(x, name), fn(*args))

  if policy is None:
    return named
  checkpoint_policy = None
  if policy == 'offload':
    checkpoint_policy = checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=[],
        names_which_can_be_offloaded=[name],
        offload_src='device',
        offload_dst='pinned_host',
    )
  return nnx.remat(named, prevent_cse=False, policy=checkpoint_policy)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainState:
  """Parameters being trained, and the state of their optimization.

  Attributes:
    params: The model's parameters.
    opt_state: State of the optimizer.
    ema_params: Exponential moving average of `params` over training steps.
    skipped_steps: Number of training steps skipped because their loss,
      gradient or update was not finite, see `Trainer.skip_non_finite`.
  """

  params: nnx.State
  opt_state: optax.OptState
  ema_params: nnx.State
  skipped_steps: jax.Array


TrainStepFn = Callable[
    [TrainState, int | jax.Array, Datasets, Datasets],
    tuple[TrainState, jax.Array, jax.Array, jax.Array],
]


def _all_finite(tree) -> jax.Array:
  """Returns whether every element of the arrays of `tree` is finite."""
  return jnp.all(
      jnp.asarray([jnp.isfinite(x).all() for x in jax.tree.leaves(tree)])
  )


def _vectorized(
    fn: Callable[..., Any], axes: cx.Coordinate, mesh: parallelism.Mesh
) -> Callable[..., Any]:
  """Returns `fn(model, *args)` mapped over `axes` of the fields in `args`.

  Axes named like axes of the SPMD mesh of `mesh` stay sharded over them in
  `fn`, so that sharding constraints in `fn` keep them sharded.
  """
  return module_utils.vectorize_module_fn(
      fn, {}, axes, allow_non_vector_axes=True, mesh=mesh
  )


@dataclasses.dataclass(frozen=True)
class _Level:
  """Datasets of targets that share target times, a level of nested scans.

  Attributes:
    timedelta: Target times of the datasets.
    keys: Data keys of the datasets.
    repeats: Number of target times per target time of the next coarser level,
      or over the rollout for the coarsest level.
  """

  timedelta: coordinates.TimeDelta
  keys: tuple[str, ...]
  repeats: int


def _rollout_levels(
    targets: Datasets,
    queries_spec: data_specs.QueriesSpec,
    timestep: np.timedelta64,
) -> tuple[tuple[_Level, ...], int]:
  """Returns the levels of target times of `targets`, finest first.

  Datasets may have different target times, as long as they nest: the spacing
  of each is a multiple of the next finer spacing, and all end at the same
  timedelta. A rollout then observes each dataset at its own times in nested
  scans, as terrax's `RolloutTrainer` does. terrax's `scan_utils` groups the
  variables of a flat spec and adds a level for the model timestep, whereas
  the levels here are of datasets, which evaluators are keyed by, and the
  finest level takes the model steps between its target times.

  Args:
    targets: Datasets of targets, each with one `TimeDelta` axis.
    queries_spec: Queries of the targets. Datasets queried without data are
      observed at the finest level.
    timestep: The model's timestep.

  Returns:
    The levels, and the number of model steps between target times of the
    finest level.

  Raises:
    ValueError: If there are no targets, the variables of a dataset do not
      share one `TimeDelta` axis, target times are not evenly spaced by a
      multiple of `timestep` starting one spacing after the initial time, or
      the target times of datasets do not nest.
  """
  keys_by_axis: dict[coordinates.TimeDelta, list[str]] = {}
  for key, dataset in targets.items():
    axes = {
        cx.coords.extract(f.coordinate, coordinates.TimeDelta)
        for f in dataset.values()
    }
    if len(axes) > 1:
      raise ValueError(
          f'Targets of {key} must share one TimeDelta axis, got {axes}.'
      )
    for axis in axes:
      keys_by_axis.setdefault(axis, []).append(key)
  if not keys_by_axis:
    raise ValueError(
        'There are no targets: the queries select no variables of the inputs.'
    )
  for axis in keys_by_axis:
    deltas = axis.deltas
    if not deltas.size:
      raise ValueError('There are no targets: the inputs end at timedelta 0.')
    expected = deltas[0] * np.arange(1, deltas.size + 1)
    if deltas[0] % timestep or not np.array_equal(deltas, expected):
      raise ValueError(
          'Targets must be evenly spaced by a multiple of the model timestep'
          f' {timestep}, starting one spacing after the initial time, got'
          f' {deltas}.'
      )
  axes = sorted(keys_by_axis, key=lambda axis: axis.deltas[0])
  spacings = [axis.deltas[0] for axis in axes]
  ends = {axis.deltas[-1] for axis in axes}
  nest = all(not b % a for a, b in zip(spacings, spacings[1:]))
  if len(ends) > 1 or not nest:
    raise ValueError(
        'Target times of datasets must nest: each spacing a multiple of the'
        ' next finer one, all ending at the same timedelta. Got'
        f' {[axis.deltas for axis in axes]}.'
    )
  (end,) = ends
  repeats = [int(b // a) for a, b in zip(spacings, [*spacings[1:], end])]
  observed = {k for keys in keys_by_axis.values() for k in keys}
  unobserved = [k for k in queries_spec if k not in observed]
  levels = tuple(
      _Level(
          axis, tuple(keys_by_axis[axis] + (unobserved if i == 0 else [])), r
      )
      for i, (axis, r) in enumerate(zip(axes, repeats))
  )
  return levels, int(spacings[0] // timestep)


def _nested(tree: Any, axis: coordinates.TimeDelta, shape: tuple[int, ...]):
  """Returns fields of `tree` with `axis` as leading axes of `shape`.

  Nested scans over those axes, outermost first, slice the fields in the order
  of `axis`.
  """

  def nest(field: cx.Field) -> cx.Field:
    reshape = lambda data: jax.tree.map(lambda x: x.reshape(shape), data)
    return cx.cpmap(reshape)(field.order_as(axis, ...).untag(axis))

  return jax.tree.map(nest, tree, is_leaf=cx.is_field)


def rollout_aggregations(
    model: model_api.ModelABC,
    inputs: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    evaluations: Sequence[LossEvaluator],
    queries_spec: data_specs.QueriesSpec,
    process_observations: ProcessObservations | None = None,
    mesh: parallelism.Mesh | None = None,
    remat: RematConfig | None = None,
) -> tuple[AggregationStates, ...]:
  """Returns aggregations of evaluations of an ensemble rollout of `model`.

  Model states are initialized from the entries of `inputs` up to timedelta 0
  and observed at the timedeltas of the targets, the entries of `inputs` after
  timedelta 0 described by `queries_spec`. Each evaluator evaluates each
  observation, and its aggregations of all observations are summed.

  Datasets of targets may have different timedeltas that nest, see
  `_rollout_levels`. Each dataset is then observed at its own timedeltas, and
  datasets with the same timedeltas are observed and evaluated together.

  States are sharded by `mesh` as the model's `shard_state` constrains them,
  and predictions and targets by the 'horizontal' schema of `mesh`.

  Args:
    model: The model to roll out.
    inputs: Datasets with a `TimeDelta` axis and the batch axis of `rng`.
    forcings: Forcings over the rollout, with the batch axis of `rng`.
    rng: Keys of the ensemble members, with batch and ensemble axes.
    evaluations: Evaluators of each observation, given a `timedelta` context
      of the observation's timedelta and a `times` context of all timedeltas
      of the observed datasets.
    queries_spec: Queries of the targets.
    process_observations: Transform of predictions and targets before they are
      evaluated, e.g. adding spectral copies of datasets. Defaults to none.
    mesh: Mesh sharding the rollout. Defaults to an unsharded mesh.
    remat: Rematerialization of the rollout. Defaults to none.

  Returns:
    The aggregations of each evaluator.
  """
  process_observations = _as_transform(process_observations)
  mesh = mesh or parallelism.Mesh()
  remat = remat or RematConfig()
  axes = rng.coordinate
  init = data_loading.sel_init_fields(inputs)
  targets = data_loading.select_query_data(
      data_loading.sel_target_fields(inputs), queries_spec
  )
  levels, steps = _rollout_levels(targets, queries_spec, model.timestep)

  initial_state = _vectorized(
      lambda m, *args: m.initial_state(*args), axes, mesh
  )
  model_step = _vectorized(lambda m, *args: m.step(*args), axes, mesh)
  model_observe = _vectorized(lambda m, *args: m.observe(*args), axes, mesh)

  def step(model, state, forcings):
    return model.shard_state(model_step(model, state, forcings), mesh)

  def observe(model, state, queries, forcings):
    prediction = model_observe(model, state, queries, forcings)
    return mesh.with_sharding_constraint(prediction, 'horizontal')

  step = _rematerialized(step, remat.step_policy, 'sim_state')
  observe = _rematerialized(observe, remat.observe_policy, 'predictions')
  process = _rematerialized(
      lambda p, datasets: p(datasets), remat.process_policy, 'processed'
  )

  def level_targets(level):
    return {k: targets[k] for k in level.keys if k in targets}

  def observe_level(level, model, process_observations, state, targets_slice):
    """Returns the prediction and target of the datasets of `level`."""
    level_queries_spec = {k: queries_spec[k] for k in level.keys}
    queries = data_specs.construct_query(targets_slice, level_queries_spec)
    prediction = process(
        process_observations, observe(model, state, queries, forcings)
    )
    target = process(
        process_observations,
        data_loading.select_targets(targets_slice, level_queries_spec),
    )
    prediction = mesh.with_sharding_constraint(prediction, 'horizontal')
    target = mesh.with_sharding_constraint(target, 'horizontal')
    return prediction, target

  def scan_level(index):
    """Returns a scan over the target times of level `index` in a coarser one.

    The scan takes the model, the processing of observations, a carry of the
    state and the aggregations of each level, and the targets and timedeltas
    of the levels up to `index`. Between target times of level `index`, it
    scans the next finer level, or steps the model if there is none.
    """
    level = levels[index]
    context = {'times': level.timedelta.fields['timedelta']}
    scan_finer = scan_level(index - 1) if index else None

    def body(model, process_observations, carry, xs):
      if scan_finer is None:
        state, agg_states = carry
        for _ in range(steps):
          state = step(model, state, forcings)
      else:
        state, agg_states = scan_finer(
            model, process_observations, carry, xs[:index]
        )
      targets_slice, timedelta_slice = xs[index]
      prediction, target = observe_level(
          level, model, process_observations, state, targets_slice
      )
      step_context = context | {'timedelta': timedelta_slice}
      level_agg_states = tuple(
          terrax_trainer._combine_agg_states(  # pylint: disable=protected-access
              agg, e.with_context(step_context).evaluate(prediction, target)
          )
          for agg, e in zip(agg_states[index], evaluations, strict=True)
      )
      agg_states = (
          *agg_states[:index],
          level_agg_states,
          *agg_states[index + 1 :],
      )
      return (state, agg_states), None

    def scan(model, process_observations, carry, xs):
      carry, _ = nnx.scan(
          body, in_axes=(None, None, nnx.Carry, 0), out_axes=(nnx.Carry, 0)
      )(model, process_observations, carry, xs)
      return carry

    return scan

  state = initial_state(model, init, forcings, rng)
  agg_states = []
  xs = []
  for index, level in enumerate(levels):
    first_targets = jax.tree.map(
        lambda f: f.isel({'timedelta': 0}),
        level_targets(level),
        is_leaf=cx.is_field,
    )
    prediction, target = nnx.eval_shape(
        lambda *args, level=level: observe_level(level, *args),
        model,
        process_observations,
        state,
        first_targets,
    )
    agg_states.append(
        tuple(
            e.zeros_aggregation_states(prediction, target) for e in evaluations
        )
    )
    # Leading axes of the scans of this level and of each coarser one.
    shape = tuple(l.repeats for l in levels[index:])[::-1]
    times = level.timedelta.fields['timedelta']
    xs.append(_nested((level_targets(level), times), level.timedelta, shape))
  _, agg_states = scan_level(len(levels) - 1)(
      model, process_observations, (state, tuple(agg_states)), tuple(xs)
  )
  # Levels evaluate different datasets, whose aggregations are merged.
  return tuple(
      functools.reduce(terrax_trainer._merge_agg_states, level_agg_states)  # pylint: disable=protected-access
      for level_agg_states in zip(*agg_states, strict=True)
  )


def rollout_loss(
    model: model_api.ModelABC,
    inputs: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    loss: LossEvaluator,
    queries_spec: data_specs.QueriesSpec,
    process_observations: ProcessObservations | None = None,
    mesh: parallelism.Mesh | None = None,
    remat: RematConfig | None = None,
) -> jax.Array:
  """Returns the loss of an ensemble rollout of `model` against targets.

  The loss of each observation is aggregated, and the aggregations of all
  observations summed, before the total loss is evaluated. See
  `rollout_aggregations` for the arguments.
  """
  (agg_states,) = rollout_aggregations(
      model,
      inputs,
      forcings,
      rng,
      [loss],
      queries_spec,
      process_observations,
      mesh,
      remat,
  )
  return jnp.asarray(loss.evaluate_total({}, {}, agg_states).data)


# Merges parameters and other states into copies of a model and a processing
# of observations, see `Trainer._split`.
_Merge = Callable[
    [nnx.State, object], tuple[model_api.ModelABC, transforms.TransformABC]
]
EvalStepFn = Callable[
    [nnx.State, int | jax.Array, Datasets, Datasets],
    tuple[AggregationStates, ...],
]


@dataclasses.dataclass(frozen=True)
class Trainer:
  """Trains the parameters of a model on ensemble rollouts.

  Attributes:
    optimizer: Optimizer of the model's parameters.
    loss: Evaluator of the loss of each observation, see `rollout_loss`.
    queries_spec: Queries of the targets.
    ensemble_axis: Axis of the ensemble members of each sample.
    ema_num_steps: Number of training steps the moving average of parameters
      is averaged over, as the span of an exponential moving average.
    random_process_rng_seed: Seed of the keys of the ensemble members.
    process_observations: Transform of predictions and targets before the
      loss evaluates them, see `rollout_loss`. Defaults to none.
    mesh: Mesh sharding batches and ensembles of rollouts, whose field
      partitions have 'horizontal' and 'vertical' schemas, as terrax's
      `create_training_mesh` makes. Parameters are replicated over its
      devices. Defaults to an unsharded mesh.
    remat: Rematerialization of rollouts.
    skip_non_finite: Whether a step whose loss or gradient global norm is not
      finite, or whose update leaves the parameters, the optimizer state or
      the moving average with a non-finite value (e.g. by overflowing), leaves
      them all unchanged, counting the step in `TrainState.skipped_steps`.
      Otherwise such a step is applied like any other.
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
  mesh: parallelism.Mesh = dataclasses.field(default_factory=parallelism.Mesh)
  remat: RematConfig = dataclasses.field(default_factory=RematConfig)
  skip_non_finite: bool = dataclasses.field(kw_only=True)

  def __post_init__(self):
    if self.ema_num_steps < 1:
      raise ValueError(
          f'ema_num_steps must be at least 1, got {self.ema_num_steps}.'
      )

  def _replicated(self, tree):
    return train_utils.ensure_replicated(tree, mesh=self.mesh.spmd_mesh)

  def _split(self, model: model_api.ModelABC) -> tuple[_Merge, nnx.State]:
    """Returns a function merging parameters into copies of modules.

    nnx transforms refuse modules from outer traces, so jitted functions take
    the model and the processing of observations as split states and merge
    them back. Their states other than parameters are returned to be passed
    to jitted functions as arguments, so that their arrays are not compiled
    into the functions as constants.

    Args:
      model: Model whose parameters are replaced by those given.

    Returns:
      A function taking parameters and the states returned here, and returning
      copies of the model and the processing of observations, and the states.
    """
    graphdef, _, non_params = nnx.split(model, nnx.Param, ...)
    process_def, process_state = nnx.split(
        _as_transform(self.process_observations)
    )

    def merge(params, states):
      non_params, process_state = states
      return (
          nnx.merge(graphdef, params, non_params, copy=True),
          nnx.merge(process_def, process_state, copy=True),
      )

    return merge, self._replicated((non_params, process_state))

  def init(self, model: model_api.ModelABC) -> TrainState:
    """Returns the state of training starting from the parameters of `model`."""
    params = self._replicated(nnx.state(model, nnx.Param))
    return self._replicated(
        TrainState(
            params,
            self.optimizer.init(params),
            params,
            jnp.zeros((), jnp.int32),
        )
    )

  def _rng(
      self, batch_axis: cx.Coordinate, seed: int, step: jax.Array
  ) -> cx.Field:
    keys = train_utils.batch_and_ensemble_parallel_rng_key(
        batch_size=batch_axis.shape[0],
        ensemble_size=self.ensemble_axis.size,
        # Typed as ints, but traced steps are folded into the keys the same way.
        seeds=(seed, step),  # pyrefly: ignore[bad-argument-type]
        mesh=self.mesh.spmd_mesh,
    )
    return cx.field(keys, batch_axis, self.ensemble_axis)

  def train_step_fn(self, model: model_api.ModelABC) -> TrainStepFn:
    """Returns a jitted function taking one optimizer step on `model`.

    The function takes the training state, the index of the step, from which
    the keys of the ensemble are drawn, and the inputs and forcings of a batch,
    see `rollout_loss`, with a batch axis named `batch`. It returns the
    training state after the step, the loss before it, the global norm of the
    gradient of that loss and whether the parameters, optimizer state and
    moving average that the step's update makes are all finite, whether or not
    the step is skipped, see `skip_non_finite`.

    Args:
      model: Model whose parameters are trained. Its parameters are replaced by
        those of the training state, and its other variables are held at their
        values when this is called.
    """
    merge, states = self._split(model)
    decay = 1 - 2 / (self.ema_num_steps + 1)

    @jax.jit
    def jitted_step(state, step, inputs, forcings, states):
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      rng = self._rng(field.axes['batch'], self.random_process_rng_seed, step)

      def loss_fn(params):
        model, process_observations = merge(params, states)
        return rollout_loss(
            model,
            inputs,
            forcings,
            rng,
            self.loss,
            self.queries_spec,
            process_observations,
            self.mesh,
            self.remat,
        )

      loss, grads = jax.value_and_grad(loss_fn)(state.params)
      updates, opt_state = self.optimizer.update(
          grads, state.opt_state, state.params
      )
      params = optax.apply_updates(state.params, updates)
      ema_params = jax.tree.map(
          lambda e, p: decay * e + (1 - decay) * p, state.ema_params, params
      )
      grad_norm = optax.global_norm(grads)
      # optax types the updated params as a generic pytree of `params`' type.
      new_state = TrainState(params, opt_state, ema_params, state.skipped_steps)  # pyrefly: ignore[bad-argument-type]
      # A finite loss and gradient can still make a non-finite update, e.g.
      # by overflowing.
      updated_finite = _all_finite((params, opt_state, ema_params))
      if self.skip_non_finite:
        # optax.apply_if_finite is not used: it checks only the gradient, not
        # the loss or the update, it cannot keep the moving average from
        # moving, and after `max_consecutive_errors` non-finite gradients it
        # applies them rather than skipping.
        # A NaN loss can have a finite gradient, e.g. from NaN targets.
        finite = jnp.isfinite(grad_norm) & jnp.isfinite(loss) & updated_finite
        new_state = jax.tree.map(
            lambda new, old: jnp.where(finite, new, old), new_state, state
        )
        new_state = dataclasses.replace(
            new_state,
            skipped_steps=state.skipped_steps
            + jnp.logical_not(finite).astype(jnp.int32),
        )
      return self._replicated(new_state), loss, grad_norm, updated_finite

    def train_step(state, step, inputs, forcings):
      return jitted_step(state, step, inputs, forcings, states)

    return train_step

  def eval_step_fn(
      self,
      model: model_api.ModelABC,
      evaluations: Sequence[LossEvaluator],
      queries_spec: data_specs.QueriesSpec,
  ) -> EvalStepFn:
    """Returns a jitted function evaluating rollouts of `model`.

    The function takes parameters of the model, the index of the batch, from
    which the keys of the ensemble are drawn with seed 0 as in terrax's
    `RolloutTrainer`, and the inputs and forcings of a batch. It returns the
    aggregations of each of `evaluations`, see `rollout_aggregations`.

    Args:
      model: Model whose parameters are replaced by those given.
      evaluations: Evaluators of each observation.
      queries_spec: Queries of the targets.
    """
    merge, states = self._split(model)

    @jax.jit
    def jitted_step(params, batch, inputs, forcings, states):
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      rng = self._rng(field.axes['batch'], 0, batch)
      model, process_observations = merge(params, states)
      return rollout_aggregations(
          model,
          inputs,
          forcings,
          rng,
          evaluations,
          queries_spec,
          process_observations,
          self.mesh,
      )

    def eval_step(params, batch, inputs, forcings):
      return jitted_step(params, batch, inputs, forcings, states)

    return eval_step
