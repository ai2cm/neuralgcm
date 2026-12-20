"""Metrics of evaluations during training, recorded as terrax records them.

An evaluation rolls out the model on batches of samples, aggregating metrics
and losses of each batch with terrax evaluators, see
`training.Trainer.eval_step_fn`. `metric_values` and `loss_values` turn the
summed aggregations of all batches into named values, with the names terrax's
`RolloutTrainer` records them under. They follow
`RolloutTrainer._compute_metrics_from_stats`, a method of a trainer with
terrax's training schedules, which training here does not build. Savers record them, as `OnlineEvalMetrics`
of the training data, the evaluation data and the evaluation data with the
moving average of the parameters.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import Any

import numpy as np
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
  total = float(np.asarray(evaluator.evaluate_total({}, {}, agg).data))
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
      # Only losses have the totals and debug terms recorded here.
      if not isinstance(metric, metrics_base.Loss):
        raise TypeError(f'Loss term {term!r} is not a loss, got {metric}.')
      term_values = agg[term].metric_values(metric)
      term_total = (
          weight
          * term_weights.get(term, 1.0)
          * float(np.asarray(metric.total(term_values).data))
      )
      contribution = term_total / total if total else 0.0
      values[f'{name}_relative_contributions/{data_key}_{term}'] = contribution
      group = '_'.join([name, *path, term])
      debug_terms = metric.debug_terms(agg[term].mean_statistics(), term_values)
      for debug_name in sorted(debug_terms):
        values[f'{group}/{debug_name}'] = float(
            np.asarray(debug_terms[debug_name].data)
        )

  collect(evaluator, agg, [], 1.0)
  return values


def flat_values(online_metrics: OnlineEvalMetrics) -> dict[str, float]:
  """Returns values of `online_metrics` keyed `{split}/{key}`, as logged.

  Splits are `train`, `eval` and `eval_ema`, and timings are keyed by their
  names alone.
  """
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
    self.run.log(flat_values(online_metrics), step=step)

  def log_train(self, step: int, values: Mapping[str, float]) -> None:
    """Logs values, such as the loss, of the training step ending at `step`."""
    self.run.log(dict(values), step=step)

  def finish(self) -> None:
    """Marks the wandb run as finished."""
    self.run.finish()
