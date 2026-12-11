"""Metrics of evaluations during training, recorded as terrax records them.

An evaluation rolls out the model on batches of samples, aggregating metrics
and losses of each batch with terrax evaluators, see
`training.Trainer.eval_step_fn`. `metric_values` and `loss_values` turn the
summed aggregations of all batches into named values, with the names terrax's
`RolloutTrainer` records them under. Savers record them, as `OnlineEvalMetrics`
of the training data, the evaluation data and the evaluation data with the
moving average of the parameters.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import dataclasses
from typing import Any

import jax
from terrax.metrics import aggregation
from terrax.metrics import base as metrics_base
from terrax.metrics import evaluators
from terrax.training import trainer as terrax_trainer

AggregationStates = Any
EvaluatorLike = (
    evaluators.Evaluator
    | evaluators.FlattenedEvaluator
    | evaluators.NestedEvaluators
)
OnlineEvalMetrics = terrax_trainer.OnlineEvalMetrics
OnlineMetricsSaver = terrax_trainer.OnlineMetricsSaver
JsonMetricsSaver = terrax_trainer.JsonMetricsSaver


def summed(aggregations: Iterable[AggregationStates]) -> AggregationStates:
  """Returns the sum of aggregation states of the same structure."""

  def add(a, b):
    return jax.tree.map(
        lambda x, y: x + y,
        a,
        b,
        is_leaf=lambda x: isinstance(x, aggregation.AggregationState),
    )

  aggregations = iter(aggregations)
  try:
    total = next(aggregations)
  except StopIteration:
    raise ValueError('There are no aggregations to sum.') from None
  for agg in aggregations:
    total = add(total, agg)
  return total


def metric_values(
    name: str, evaluator: EvaluatorLike, agg: AggregationStates
) -> dict[str, float]:
  """Returns values of the metrics of `evaluator`, keyed as terrax keys them.

  Keys are `name`, the keys of nested evaluators and the metric's key joined
  by '.', then '/' and the variable, such as
  `eval.era5:pressure.rmse_P500_24h/temperature`.

  Args:
    name: Name of the evaluation.
    evaluator: Evaluator of the metrics.
    agg: Aggregation states of `evaluator`, summed over batches.
  """
  values = {}

  def flatten(nested: Mapping[str, Any], prefix: list[str]):
    for key in sorted(nested):
      value = nested[key]
      # Nested evaluators return dicts of values, which nest by key.
      if isinstance(value, Mapping):
        flatten(value, [*prefix, key])
      else:
        values['.'.join(prefix) + '/' + str(key)] = float(value.data)

  flatten(evaluator.evaluate_metrics({}, {}, agg), [name])
  return values


def loss_values(
    name: str, evaluator: EvaluatorLike, agg: AggregationStates
) -> dict[str, float]:
  """Returns the total loss of `evaluator` and its terms, as terrax keys them.

  The total is keyed `{name}.total`. Each term of a loss metric of a nested
  evaluator, with data key path `path` joined by '_', has its fraction of
  the total keyed `{name}_relative_contributions/{path}_{term}`, and each of
  its debug terms keyed `{name}_{path}_{term}/{debug_term}`.

  Args:
    name: Name of the evaluation.
    evaluator: Evaluator of the loss.
    agg: Aggregation states of `evaluator`, summed over batches.
  """
  total = float(evaluator.evaluate_total({}, {}, agg).data)
  values = {f'{name}.total': total}

  def collect(evaluator, agg, path, weight):
    # Evaluators of each type nest their aggregations differently, so terms
    # are found by the evaluator's type, as terrax finds them.
    if isinstance(evaluator, evaluators.NestedEvaluators):
      weights = evaluator.evaluator_weights or {}
      for key in sorted(agg):
        sub_evaluator = evaluator.evaluators.get(
            key, evaluator.default_evaluator
        )
        if sub_evaluator:
          sub_weight = weight * weights.get(key, 1.0)
          collect(sub_evaluator, agg[key], [*path, key], sub_weight)
      return
    if isinstance(evaluator, evaluators.FlattenedEvaluator):
      evaluator = evaluator.evaluator
    data_key = '_'.join(path)
    term_weights = evaluator.term_weights or {}
    for term in sorted(evaluator.metrics):
      metric = evaluator.metrics[term]
      if not isinstance(metric, metrics_base.Loss):
        raise TypeError(f'Loss term {term!r} is not a loss, got {metric}.')
      term_values = agg[term].metric_values(metric)
      term_total = (
          weight
          * term_weights.get(term, 1.0)
          * float(metric.total(term_values).data)
      )
      contribution = term_total / total if total else 0.0
      values[f'{name}_relative_contributions/{data_key}_{term}'] = contribution
      group = '_'.join([name, *path, term])
      debug_terms = metric.debug_terms(agg[term].mean_statistics(), term_values)
      for debug_name in sorted(debug_terms):
        values[f'{group}/{debug_name}'] = float(debug_terms[debug_name].data)

  collect(evaluator, agg, [], 1.0)
  return values


def merged(metrics: Iterable[OnlineEvalMetrics]) -> OnlineEvalMetrics:
  """Returns metrics of several evaluations as one, summing their durations.

  Raises:
    ValueError: If evaluations record values of the same key.
  """
  result = OnlineEvalMetrics(seconds_per_evaluation=0.0)
  for m in metrics:
    for split in ('train', 'eval', 'eval_ema'):
      values = getattr(result, split)
      if collisions := values.keys() & getattr(m, split).keys():
        raise ValueError(f'Evaluations both record {sorted(collisions)}.')
      values.update(getattr(m, split))
    result.seconds_per_evaluation += m.seconds_per_evaluation or 0.0
    if m.seconds_per_train_step is not None:
      result.seconds_per_train_step = m.seconds_per_train_step
  return result


def _flat(online_metrics: OnlineEvalMetrics) -> dict[str, float]:
  """Returns values of `online_metrics` keyed `{split}/{key}`."""
  values = {}
  for field in dataclasses.fields(online_metrics):
    value = getattr(online_metrics, field.name)
    # Fields are dicts of values by key, or timings.
    if isinstance(value, dict):
      values.update({f'{field.name}/{k}': v for k, v in value.items()})
    elif value is not None:
      values[field.name] = value
  return values


@dataclasses.dataclass
class WandbMetricsSaver(OnlineMetricsSaver):
  """Logs metrics and losses of training steps to a wandb run.

  Evaluation values are logged under `{split}/{key}`, with split `train`,
  `eval` or `eval_ema`, and timings under their names in `OnlineEvalMetrics`.

  Attributes:
    run: The wandb run, a `wandb.sdk.wandb_run.Run`.
  """

  run: Any

  def save(self, step: int, online_metrics: OnlineEvalMetrics) -> None:
    self.run.log(_flat(online_metrics), step=step)

  def log_loss(self, step: int, loss: float) -> None:
    """Logs the loss of the training step that ends at `step`."""
    self.run.log({'loss': loss}, step=step)
