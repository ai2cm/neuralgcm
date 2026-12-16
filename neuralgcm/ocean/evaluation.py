"""The metrics an ocean's evaluated forecasts are logged by.

terrax's trainer scores each evaluation's forecasts by the training loss and,
beside it, by a metrics evaluator (`EvalSchema.metrics_evaluator`), logging
each of its values as `{schema name}.{dataset}.{metric}/{variable}`.
`unstructured_mesh_forecast_metrics` is that evaluator for an ocean on an
unstructured mesh: metrics of the stepper's inputs, the fields the model
forecasts, each averaged over the ocean's area on its layout
(`losses.unstructured_mesh_area_weighting` and
`losses.unstructured_mesh_ocean_mask_weighting`), over the forecasts and over
their lead times, in the field's own units:

  rmse           the root mean squared error of every input;
  bias           its mean error, the forecast's drift, which the RMSE hides;
  rmse_{name}    the RMSE on one level, of every input on the levels, for
                 each level a config names.

Each metric is one number for each field, as the trainer logs it. The loss
alone trains the model; the metrics are only logged.
"""

from __future__ import annotations

from collections.abc import Mapping

from neuralgcm.ocean import coordinates
from neuralgcm.ocean import losses
from neuralgcm.ocean import stepper as stepper_lib
from terrax.core import transforms
from terrax.core import typing as terrax_typing
from terrax.metrics import aggregation
from terrax.metrics import base
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators


def unstructured_mesh_forecast_metrics(
    stepper: stepper_lib.OceanStepper,
    *,
    data_key: str,
    levels: Mapping[str, int] | None = None,
) -> evaluators.NestedEvaluators:
  """The metrics an ocean's evaluated forecasts are logged by.

  Args:
    stepper: the stepper whose inputs are scored, on its mesh.
    data_key: the key of the forecasts and targets, as the model's
      `data_key`.
    levels: the levels, from 0 at the top, on which the inputs on the levels
      are scored on their own, each under the name its RMSE is logged by,
      `rmse_{name}`, such as `{'0-5m': 0}`; None for none.

  Returns:
    The metrics (module docstring), as terrax's trainer takes them.

  Raises:
    ValueError: one of `levels` is not one of the stepper's levels, or an
      input on the levels holds no ocean on it.
  """
  inputs = tuple(stepper.input_coordinates)
  layered = tuple(
      name
      for name, coordinate in stepper.input_coordinates.items()
      if coordinates.LEVELS in coordinate.dims
  )
  every_input = transforms.SelectKeys(keys=inputs)
  on_levels = transforms.SelectKeys(keys=layered)
  area = losses.unstructured_mesh_area_weighting(stepper, inputs)
  whole = aggregation.Aggregator(
      dims_to_reduce=losses.DIMS_TO_REDUCE,
      weight_by=[
          area,
          losses.unstructured_mesh_ocean_mask_weighting(stepper, inputs),
      ],
  )
  metrics: dict[str, base.Metric] = {
      'rmse': deterministic_metrics.RMSE(),
      'bias': deterministic_metrics.Bias(),
  }
  getters: dict[str, terrax_typing.Transform] = {
      'rmse': every_input,
      'bias': every_input,
  }
  aggregators = {'rmse': whole, 'bias': whole}
  for name, level in (levels or {}).items():
    metric = f'rmse_{name}'
    metrics[metric] = deterministic_metrics.RMSE()
    getters[metric] = on_levels
    aggregators[metric] = aggregation.Aggregator(
        dims_to_reduce=losses.DIMS_TO_REDUCE,
        weight_by=[
            area,
            losses.unstructured_mesh_ocean_mask_weighting(
                stepper, layered, level=level
            ),
        ],
    )
  return evaluators.NestedEvaluators({
      data_key: evaluators.Evaluator(
          metrics=metrics, aggregators=aggregators, getters=getters
      )
  })
