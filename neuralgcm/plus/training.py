"""Training of a `Model` on rollouts, by optimizing its parameters.

A training step initializes an ensemble of model states for each sample of a
batch, steps the states forward, observes them at the times of the targets and
scores the observations against the targets with a loss evaluator. The
gradient of the loss with respect to the model's trainable parameters, all of
them or a subset, updates them with an optax optimizer, and an exponential
moving average of the parameters is kept alongside. Other parameters are
frozen at their values.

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
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import per_device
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

Datasets = dict[str, dict[str, cx.Field]]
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
    params: All of the model's parameters, trainable and frozen.
    opt_state: State of the optimizer, of the trainable parameters only.
    ema_params: Exponential moving average of `params` over training steps.
      That of a frozen parameter is the parameter.
    skipped_steps: Number of training steps skipped because their loss or
      gradient was not finite, see `Trainer.skip_non_finite`.
  """

  params: nnx.State
  opt_state: optax.OptState
  ema_params: nnx.State
  skipped_steps: jax.Array


def variable_name(path: tuple[Any, ...]) -> str:
  """Returns the name of the variable at `path` in a model.

  A variable is named by its path: module and variable attribute names, with
  dict keys and list positions, joined by `/`, e.g.
  `physics_step/learned_physics/module/nodal_tendency_transform/tower/neural_net/encode/kernel`.
  """
  return '/'.join(map(str, path))


def parameter_names(model: nnx.Module) -> list[str]:
  """Returns the names of the parameters of `model`, see `variable_name`.

  Raises:
    ValueError: If two parameters have the same name.
  """
  names = [
      variable_name(path)
      for path, _ in nnx.to_flat_state(nnx.state(model, nnx.Param))
  ]
  if len(set(names)) != len(names):
    raise ValueError(f'Parameters of the model share names: {names}.')
  return names


# Takes the training state, the step index and a batch's inputs and forcings,
# and returns the training state after the step, the loss before it and the
# global norm of the gradient of the loss, before any clipping.
TrainStepFn = Callable[
    [TrainState, int | jax.Array, Datasets, Datasets],
    tuple[TrainState, jax.Array, jax.Array],
]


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


_NO_PUSHFORWARD = np.timedelta64(0, 's')


def _pushforward_steps(
    pushforward: np.timedelta64, timestep: np.timedelta64
) -> int:
  """Returns the number of model steps of `pushforward`.

  Raises:
    ValueError: If `pushforward` is negative or not a multiple of `timestep`.
  """
  steps, remainder = divmod(pushforward, timestep)
  if pushforward < _NO_PUSHFORWARD or remainder:
    raise ValueError(
        'pushforward must be a non-negative multiple of the model timestep'
        f' {timestep}, got {pushforward}.'
    )
  return int(steps)


def _after_pushforward(
    targets: Datasets, pushforward: np.timedelta64
) -> Datasets:
  """Returns targets after `pushforward`, with timedeltas counted from it."""
  after = data_loading.sel_timedelta_fields(
      targets, slice(pushforward + np.timedelta64(1, 's'), None)
  )

  def shift(field):
    axis = cx.coords.extract(field.coordinate, coordinates.TimeDelta)
    shifted = coordinates.TimeDelta(axis.deltas - pushforward)
    return field.order_as(axis, ...).untag(axis).tag(shifted, ...)

  return jax.tree.map(shift, after, is_leaf=cx.is_field)


def _data_until(tree, end: np.timedelta64):
  """Returns fields of `tree` at timedeltas up to `end`, others unchanged."""

  def select(field):
    if 'timedelta' not in field.dims:
      return field
    return data_loading.sel_timedelta_fields(field, slice(None, end))

  return jax.tree.map(select, tree, is_leaf=cx.is_field)


def _pushforward(
    model: model_lib.Model,
    initial_state: Callable[..., model_lib.ModelState],
    advance: Callable[..., model_lib.ModelState],
    init: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    steps: int,
) -> model_lib.ModelState:
  """Returns states initialized from `init` and advanced `steps` model steps.

  The states are computed from the parameters of `model` under
  `jax.lax.stop_gradient`, so that no value of the computation is kept for
  the backward pass, and returned under `jax.lax.stop_gradient`.
  """
  graphdef, params, others = nnx.split(model, nnx.Param, ...)
  frozen = nnx.merge(graphdef, jax.lax.stop_gradient(params), others, copy=True)
  state = initial_state(frozen, init, forcings, rng)

  def body(model, state):
    return advance(model, state, forcings)

  state = nnx.scan(
      body, in_axes=(None, nnx.Carry), out_axes=nnx.Carry, length=steps
  )(frozen, state)
  return jax.lax.stop_gradient(state)


def rollout_aggregations(
    model: model_lib.Model,
    inputs: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    evaluations: Sequence[LossEvaluator],
    queries_spec: data_specs.QueriesSpec,
    process_observations: ProcessObservations | None = None,
    mesh: parallelism.Mesh | None = None,
    remat: RematConfig | None = None,
    pushforward: np.timedelta64 = _NO_PUSHFORWARD,
) -> tuple[AggregationStates, ...]:
  """Returns aggregations of evaluations of an ensemble rollout of `model`.

  Model states are initialized from the entries of `inputs` up to timedelta 0
  and observed at the timedeltas of the targets, the entries of `inputs` after
  timedelta 0 described by `queries_spec`. Each evaluator evaluates each
  observation, and its aggregations of all observations are summed.

  With a `pushforward`, the pushforward trick (Brandstetter et al. 2022), the
  initial states are first stepped forward over `pushforward` without being
  observed, and the rollout that is scored starts from where they end up.
  Only targets after `pushforward` are scored, against predictions at the
  same times; evaluators see their timedeltas counted from the end of the
  pushforward. Nothing before the end of the pushforward is differentiated:
  its states are computed from parameters under `jax.lax.stop_gradient`, so
  they hold no values for the backward pass and need no rematerialization,
  and the state it ends in is under `jax.lax.stop_gradient` too. Each
  ensemble member's random processes continue from its own pushforward.

  Prognostics, predictions and targets are sharded by the 'horizontal'
  schema of `mesh`. Terrax's `RolloutTrainer` also constrains the sharding of
  the model context, which here is left to XLA.

  Args:
    model: The model to roll out.
    inputs: Datasets with a `TimeDelta` axis and the batch axis of `rng`.
    forcings: Forcings over the rollout, with the batch axis of `rng`.
    rng: Keys of the ensemble members, with batch and ensemble axes.
    evaluations: Evaluators of each observation, given a `timedelta` context
      of the observation's timedelta and a `times` context of all target
      timedeltas.
    queries_spec: Queries of the targets.
    process_observations: Transform of predictions and targets before they are
      evaluated, e.g. adding spectral copies of datasets. Defaults to none.
    mesh: Mesh sharding the rollout. Defaults to an unsharded mesh.
    remat: Rematerialization of the scored rollout. Defaults to none.
    pushforward: Duration the initial states are stepped forward before the
      scored rollout, a non-negative multiple of the model timestep. `inputs`
      and `forcings` cover it as well as the scored rollout. Defaults to none.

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
  pushforward_steps = _pushforward_steps(pushforward, model.timestep)
  if pushforward_steps:
    targets = _after_pushforward(targets, pushforward)
  timedelta, steps = _target_timedelta(targets, model.timestep)
  context = {'times': timedelta.fields['timedelta']}

  initial_state = _vectorized(
      lambda m, *args: m.initial_state(*args), axes, mesh
  )
  model_step = _vectorized(lambda m, *args: m.step(*args), axes, mesh)
  model_observe = _vectorized(lambda m, *args: m.observe(*args), axes, mesh)

  def step(model, state, forcings):
    state = model_step(model, state, forcings)
    prognostics = mesh.with_sharding_constraint(state.prognostics, 'horizontal')
    return dataclasses.replace(state, prognostics=prognostics)

  def observe(model, state, queries, forcings):
    prediction = model_observe(model, state, queries, forcings)
    return mesh.with_sharding_constraint(prediction, 'horizontal')

  advance = step
  step = _rematerialized(step, remat.step_policy, 'sim_state')
  observe = _rematerialized(observe, remat.observe_policy, 'predictions')
  process = _rematerialized(
      lambda p, datasets: p(datasets), remat.process_policy, 'processed'
  )

  def observe_step(model, process_observations, state, targets_slice):
    for _ in range(steps):
      state = step(model, state, forcings)
    queries = data_specs.construct_query(targets_slice, queries_spec)
    prediction = process(
        process_observations, observe(model, state, queries, forcings)
    )
    target = process(
        process_observations,
        data_loading.select_targets(targets_slice, queries_spec),
    )
    prediction = mesh.with_sharding_constraint(prediction, 'horizontal')
    target = mesh.with_sharding_constraint(target, 'horizontal')
    return state, prediction, target

  def scan_body(model, process_observations, carry, xs):
    state, agg_states = carry
    targets_slice, timedelta_slice = xs
    state, prediction, target = observe_step(
        model, process_observations, state, targets_slice
    )
    step_context = context | {'timedelta': timedelta_slice}
    agg_states = tuple(
        terrax_trainer._combine_agg_states(  # pylint: disable=protected-access
            agg, e.with_context(step_context).evaluate(prediction, target)
        )
        for agg, e in zip(agg_states, evaluations, strict=True)
    )
    return (state, agg_states), None

  if pushforward_steps:
    state = _pushforward(
        model, initial_state, advance, init, forcings, rng, pushforward_steps
    )
  else:
    state = initial_state(model, init, forcings, rng)
  first_targets = jax.tree.map(
      lambda f: f.isel({'timedelta': 0}), targets, is_leaf=cx.is_field
  )
  _, prediction, target = nnx.eval_shape(
      observe_step, model, process_observations, state, first_targets
  )
  agg_states = tuple(
      e.zeros_aggregation_states(prediction, target) for e in evaluations
  )
  xs = (
      _leading(targets, timedelta),
      context['times'].order_as(timedelta).untag(timedelta),
  )
  (_, agg_states), _ = nnx.scan(
      scan_body, in_axes=(None, None, nnx.Carry, 0), out_axes=(nnx.Carry, 0)
  )(model, process_observations, (state, agg_states), xs)
  return agg_states


def rollout_loss(
    model: model_lib.Model,
    inputs: Datasets,
    forcings: Datasets,
    rng: cx.Field,
    loss: LossEvaluator,
    queries_spec: data_specs.QueriesSpec,
    process_observations: ProcessObservations | None = None,
    mesh: parallelism.Mesh | None = None,
    remat: RematConfig | None = None,
    pushforward: np.timedelta64 = _NO_PUSHFORWARD,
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
      pushforward,
  )
  return jnp.asarray(loss.evaluate_total({}, {}, agg_states).data)


@dataclasses.dataclass(frozen=True)
class Unsharded:
  """A model and a processing of observations built without a mesh.

  They roll out one device's samples under `jax.shard_map`, which does not
  allow the sharding constraints of modules built with a mesh.

  Attributes:
    model: The model, whose parameters and other variables are replaced by
      those of the model built with the mesh.
    process_observations: The processing of predictions and targets.
  """

  model: model_lib.Model
  process_observations: ProcessObservations


# Merges parameters and other states into copies of a model and a processing
# of observations, see `Trainer._split`.
_Merge = Callable[
    [nnx.State, object], tuple[model_lib.Model, transforms.TransformABC]
]
EvalStepFn = Callable[
    [nnx.State, int | jax.Array, Datasets, Datasets],
    tuple[AggregationStates, ...],
]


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
    trainable_parameters: nnx filter selecting the trainable parameters among
      the model's `nnx.Param` variables, as terrax's `RolloutTrainer` takes
      it: `nnx.Param` trains all of them. The others are frozen: they get no
      gradient and no optimizer state, so no update, and their moving
      average is their value. Training state keeps all parameters, so that
      evaluations and checkpoints hold frozen ones too.
    random_process_rng_seed: Seed of the keys of the ensemble members.
    process_observations: Transform of predictions and targets before the
      loss evaluates them, see `rollout_loss`. Defaults to none.
    mesh: Mesh sharding batches and ensembles of rollouts, whose field
      partitions have 'horizontal' and 'vertical' schemas, as terrax's
      `create_training_mesh` makes. Parameters are replicated over its
      devices. Defaults to an unsharded mesh.
    remat: Rematerialization of rollouts.
    skip_non_finite: Whether a step whose loss or gradient global norm is not
      finite leaves the parameters, the optimizer state and the moving
      average unchanged, counting the step in `TrainState.skipped_steps`.
      Otherwise its update is applied, so a NaN gradient makes the parameters
      NaN.
  """

  optimizer: optax.GradientTransformation
  loss: LossEvaluator
  queries_spec: data_specs.QueriesSpec
  ensemble_axis: cx.SizedAxis
  ema_num_steps: int
  trainable_parameters: nnx.filterlib.Filter
  random_process_rng_seed: int = 0
  process_observations: ProcessObservations = dataclasses.field(
      default_factory=transforms.Identity
  )
  mesh: parallelism.Mesh = dataclasses.field(default_factory=parallelism.Mesh)
  remat: RematConfig = dataclasses.field(default_factory=RematConfig)
  skip_non_finite: bool = False

  def __post_init__(self):
    if self.ema_num_steps < 1:
      raise ValueError(
          f'ema_num_steps must be at least 1, got {self.ema_num_steps}.'
      )

  def _replicated(self, tree):
    return train_utils.ensure_replicated(tree, mesh=self.mesh.spmd_mesh)

  def _split(self, model: model_lib.Model) -> tuple[_Merge, nnx.State]:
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

  def _split_trainable(self, params: nnx.State) -> tuple[nnx.State, nnx.State]:
    """Returns the trainable and the frozen parameters of `params`."""
    # Unpacked, since split_state is typed to return a variable-length tuple.
    trainable, frozen = nnx.split_state(params, self.trainable_parameters, ...)
    return trainable, frozen

  def trainable_parameter_names(self, model: model_lib.Model) -> list[str]:
    """Returns the names of the trainable parameters of `model`, sorted.

    See `variable_name`.
    """
    trainable, _ = self._split_trainable(nnx.state(model, nnx.Param))
    return sorted(
        variable_name(path) for path, _ in nnx.to_flat_state(trainable)
    )

  def init(self, model: model_lib.Model) -> TrainState:
    """Returns the state of training starting from the parameters of `model`.

    Raises:
      ValueError: If `model` has parameters, but `trainable_parameters`
        selects none of them.
    """
    params = self._replicated(nnx.state(model, nnx.Param))
    trainable, _ = self._split_trainable(params)
    # A model without parameters trains none, as in terrax's `RolloutTrainer`.
    if jax.tree.leaves(params) and not jax.tree.leaves(trainable):
      raise ValueError(
          'trainable_parameters matches no parameter of the model.'
      )
    return self._replicated(
        TrainState(
            params,
            self.optimizer.init(trainable),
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

  def train_step_fn(
      self,
      model: model_lib.Model,
      pushforward: np.timedelta64 = _NO_PUSHFORWARD,
      data_end: np.timedelta64 | None = None,
  ) -> TrainStepFn:
    """Returns a jitted function taking one optimizer step on `model`.

    The function takes the training state, the index of the step, from which
    the keys of the ensemble are drawn, and the inputs and forcings of a batch,
    see `rollout_loss`, with a batch axis named `batch`. It returns the
    training state after the step, the loss before it and the global norm of
    the loss's gradient, before the optimizer clips it, if it does.

    Args:
      model: Model whose parameters are trained. Its parameters are replaced by
        those of the training state, and its other variables are held at their
        values when this is called.
      pushforward: Duration rollouts are stepped forward before they are
        scored, see `rollout_aggregations`. Defaults to none.
      data_end: Last timedelta of the inputs and forcings that are used, or
        all of them if unset. Data after it is dropped, so that data loaded
        for a longer pushforward scores a rollout of the same length after
        `pushforward`.
    """
    merge, states = self._split(model)
    decay = 1 - 2 / (self.ema_num_steps + 1)

    @jax.jit
    def jitted_step(state, step, inputs, forcings, states):
      if data_end is not None:
        inputs, forcings = _data_until((inputs, forcings), data_end)
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      rng = self._rng(field.axes['batch'], self.random_process_rng_seed, step)

      trainable, frozen = self._split_trainable(state.params)

      def loss_fn(trainable):
        params = nnx.merge_state(trainable, frozen)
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
            pushforward,
        )

      # Frozen parameters are left out of the gradient and the optimizer, and
      # are passed through unchanged.
      loss, grads = jax.value_and_grad(loss_fn)(trainable)
      grad_norm = optax.global_norm(grads)
      updates, opt_state = self.optimizer.update(
          grads, state.opt_state, trainable
      )
      trainable = optax.apply_updates(trainable, updates)
      ema_trainable, _ = self._split_trainable(state.ema_params)
      ema_trainable = jax.tree.map(
          lambda e, p: decay * e + (1 - decay) * p, ema_trainable, trainable
      )
      # optax types the updated params as a generic pytree, not a state.
      params = nnx.merge_state(trainable, frozen)  # pyrefly: ignore[bad-argument-type]
      ema_params = nnx.merge_state(ema_trainable, frozen)
      new_state = TrainState(params, opt_state, ema_params, state.skipped_steps)
      if self.skip_non_finite:
        # A NaN loss can have a finite gradient, e.g. from NaN targets.
        finite = jnp.isfinite(grad_norm) & jnp.isfinite(loss)
        new_state = jax.tree.map(
            lambda new, old: jnp.where(finite, new, old), new_state, state
        )
        new_state = dataclasses.replace(
            new_state,
            skipped_steps=state.skipped_steps
            + jnp.logical_not(finite).astype(jnp.int32),
        )
      return self._replicated(new_state), loss, grad_norm

    def train_step(state, step, inputs, forcings):
      return jitted_step(state, step, inputs, forcings, states)

    return train_step

  def eval_step_fn(
      self,
      model: model_lib.Model,
      evaluations: Sequence[LossEvaluator],
      queries_spec: data_specs.QueriesSpec,
      pushforward: np.timedelta64 = _NO_PUSHFORWARD,
      unsharded: Unsharded | None = None,
  ) -> EvalStepFn:
    """Returns a function evaluating rollouts of `model`.

    The function takes parameters of the model, the index of the batch, from
    which the keys of the ensemble are drawn with seed 0 as in terrax's
    `RolloutTrainer`, and the inputs and forcings of a batch. It returns the
    aggregations of each of `evaluations`, see `rollout_aggregations`.

    With `unsharded`, each device rolls out its own samples, under
    `jax.shard_map` over the mesh's batch axis, with every member of their
    ensembles (devices of the ensemble axis repeat the rollouts of their
    batch shard), and the rollout program is checked for collectives, see
    `per_device`. The aggregations of the devices are then summed, as those
    of batches are. Without it, the rollouts are sharded as training shards
    them, and XLA may compile collectives into their loops: on 8 GPUs they
    deadlocked.

    Args:
      model: Model whose parameters are replaced by those given.
      evaluations: Evaluators of each observation.
      queries_spec: Queries of the targets.
      pushforward: Duration rollouts are stepped forward before they are
        evaluated, see `rollout_aggregations`. Defaults to none.
      unsharded: The model and processing of observations built without a
        mesh, to roll out each device's samples. Fields must not be sharded
        spatially, over the z, x or y axes of the mesh.
    """
    if unsharded is not None:
      return self._per_device_eval_step_fn(
          model, evaluations, queries_spec, pushforward, unsharded
      )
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
          pushforward=pushforward,
      )

    def eval_step(params, batch, inputs, forcings):
      return jitted_step(params, batch, inputs, forcings, states)

    return eval_step

  def _per_device_eval_step_fn(
      self,
      model: model_lib.Model,
      evaluations: Sequence[LossEvaluator],
      queries_spec: data_specs.QueriesSpec,
      pushforward: np.timedelta64,
      unsharded: Unsharded,
  ) -> EvalStepFn:
    """Returns `eval_step_fn`'s function rolling out each device's samples."""
    spmd_mesh = self.mesh.spmd_mesh
    shape = dict(spmd_mesh.shape) if spmd_mesh is not None else {}
    if spatial := {a: n for a, n in shape.items() if a in 'zxy' and n > 1}:
      raise ValueError(
          "Evaluations cannot roll out each device's samples with fields"
          f' sharded spatially, over mesh axes {spatial}.'
      )
    batch_devices = shape.get('batch', 1)
    _, _, non_params = nnx.split(model, nnx.Param, ...)
    unsharded_graphdef, _, _ = nnx.split(unsharded.model, nnx.Param, ...)
    process_def, process_state = nnx.split(
        _as_transform(unsharded.process_observations)
    )
    states = self._replicated((non_params, process_state))
    replicated = jax.sharding.PartitionSpec()

    # The structure and coordinates of the aggregations, set when the
    # rollout is traced.
    structure = {}

    def local_rollout(treedef, coords, params, states, batch, arrays):
      """Returns the aggregations of one device's samples, as arrays."""
      non_params, process_state = states
      model = nnx.merge(unsharded_graphdef, params, non_params, copy=True)
      process_observations = nnx.merge(process_def, process_state, copy=True)
      inputs, forcings = per_device.join_fields(treedef, coords, arrays)
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      local_batch = field.axes['batch']
      # This device's share of the keys of all samples, as `_rng` draws them.
      keys = train_utils.batch_and_ensemble_parallel_rng_key(
          batch_size=local_batch.size * batch_devices,
          ensemble_size=self.ensemble_axis.size,
          seeds=(0, batch),
          mesh=None,
      )
      if spmd_mesh is not None:
        first = jax.lax.axis_index('batch') * local_batch.size
        keys = jax.lax.dynamic_slice_in_dim(keys, first, local_batch.size)
      rng = cx.field(keys, local_batch, self.ensemble_axis)
      aggregations = rollout_aggregations(
          model,
          inputs,
          forcings,
          rng,
          evaluations,
          queries_spec,
          process_observations,
          pushforward=pushforward,
      )
      agg_treedef, agg_coords, agg_arrays = per_device.split_fields(
          aggregations
      )
      for coord in agg_coords:
        if {'batch', 'ensemble'} & set(coord.dims):
          raise ValueError(f'An aggregation has samples or members: {coord}')
      structure['aggregations'] = agg_treedef, agg_coords
      # A leading axis of the devices of the batch axis.
      return [x[None] for x in agg_arrays]

    @jax.jit
    def rollout(params, states, batch, inputs, forcings):
      treedef, coords, arrays = per_device.split_fields((inputs, forcings))
      field = jax.tree.leaves(inputs, is_leaf=cx.is_field)[0]
      size = field.axes['batch'].size // batch_devices
      local_axes = {'batch': cx.SizedAxis('batch', size)}
      local_coords = [per_device.resized(c, local_axes) for c in coords]
      return per_device.shard_map(
          functools.partial(local_rollout, treedef, local_coords),
          spmd_mesh,
          in_specs=(
              replicated,
              replicated,
              replicated,
              [per_device.field_spec(c, ('batch',)) for c in coords],
          ),
          out_specs=jax.sharding.PartitionSpec('batch'),
      )(params, states, batch, arrays)

    @jax.jit
    def summed(arrays):
      return [x.sum(axis=0) for x in arrays]

    # Compiled rollouts, by the structure and shapes of the batch.
    compiled = {}

    def eval_step(params, batch, inputs, forcings):
      args = (params, states, np.int32(batch), inputs, forcings)
      data = (inputs, forcings)
      key = jax.tree.structure(data), tuple(
          (x.shape, x.dtype) for x in jax.tree.leaves(data)
      )
      if key not in compiled:
        program = per_device.compile_without_collectives(
            rollout, args, 'Evaluation rollout'
        )
        compiled[key] = program, structure.pop('aggregations')
      program, (agg_treedef, agg_coords) = compiled[key]
      arrays = summed(program(*args))
      return per_device.join_fields(agg_treedef, agg_coords, arrays)

    return eval_step
