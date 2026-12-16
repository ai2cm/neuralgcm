"""A loss on an unstructured ocean mesh, built from terrax's pieces.

A terrax loss is an `Evaluator`: a metric such as `MSE`, whose statistic an
`Aggregator` multiplies by its weightings (`weight_by`) and scales
(`scale_by`), sums over the reduced dimensions and divides by the sum of the
weights. terrax's `GridAreaWeighting` knows only longitude-latitude grids, and
its `CoordinateMaskWeighting` masks whole coordinate values, such as a level,
not single cells. On an unstructured mesh, the stepper gives each cell's area
(`cell_areas`) and whether it holds ocean (`ocean_mask`).

The functions here read the stepper's mesh, so each is named
`unstructured_mesh_*` to set it apart from terrax's classes. Each gives one of
terrax's own pieces, choosing each variable's field by its layout: on the
node columns, the element columns, or the surface nodes, which take the node
columns' top level.

  `unstructured_mesh_area_weighting`
      terrax's `PerVariableWeighting` of `ConstantWeighting`s of each cell's
      area: the mesh's counterpart of `GridAreaWeighting`.
  `unstructured_mesh_ocean_mask_weighting`
      the same, of one where a cell holds ocean and zero elsewhere, or on
      one level alone.
  `unstructured_mesh_variable_scaler`
      terrax's `PerVariableScaler` of each variable's weight, one number or
      one per level that holds ocean.
  `unstructured_mesh_mse`
      terrax's MSE `Evaluator` with the three.

The two weightings together make a mean over the ocean's area; either alone, a
mean over every cell's area, or over the ocean's cells counted alike.

terrax's constant weightings and scalers hold arrays, which cannot be
compared. An `Aggregator` holding one is jax pytree metadata, so a jitted
function must close over it, as terrax's and `neuralgcm.plus`'s trainers do,
rather than take it as an argument.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

import coordax as cx
from neuralgcm.ocean import coordinates
from neuralgcm.ocean import stepper as stepper_lib
import numpy as np
from terrax.core import transforms
from terrax.metrics import aggregation
from terrax.metrics import deterministic_losses
from terrax.metrics import evaluators
from terrax.metrics import scaling
from terrax.metrics import weighting

# The dimensions a loss reduces: the samples terrax's trainer stacks, and the
# mesh's cells.
DIMS_TO_REDUCE = (
    'ensemble',
    'batch',
    coordinates.NODES,
    coordinates.ELEMENTS,
    coordinates.LEVELS,
)


def _coordinate_of(
    stepper: stepper_lib.OceanStepper, name: str
) -> cx.Coordinate:
  """The coordinate of the stepper's input `name`.

  Raises:
    ValueError: `name` is not one of the stepper's inputs.
  """
  inputs = stepper.input_coordinates
  if name not in inputs:
    raise ValueError(
        f'{name!r} is not one of the inputs the loss knows the layout of,'
        f' {sorted(inputs)}'
    )
  return inputs[name]


def _levels(stepper: stepper_lib.OceanStepper) -> cx.Coordinate:
  """The levels of the stepper's columns."""
  return stepper.ocean_mask[coordinates.NODES].axes[coordinates.LEVELS]


def _on_layout(
    by_columns: Mapping[str, cx.Field], coordinate: cx.Coordinate, name: str
) -> np.ndarray:
  """The values of the cells of `coordinate`'s layout, from `by_columns`.

  Raises:
    ValueError: `coordinate` is on none of the layouts.
  """
  dims = coordinate.dims
  for columns in (coordinates.NODES, coordinates.ELEMENTS):
    if dims == (columns, coordinates.LEVELS):
      return np.asarray(by_columns[columns].data)
  if dims == (coordinates.NODES,):
    return np.asarray(by_columns[coordinates.NODES].data)[:, 0]
  raise ValueError(
      f'{name!r} lies on {dims}: neither the node or element columns nor the'
      ' surface nodes'
  )


def unstructured_mesh_area_weighting(
    stepper: stepper_lib.OceanStepper, names: Collection[str]
) -> weighting.PerVariableWeighting:
  """Weighs each cell of the variables `names` by its area (`cell_areas`).

  Args:
    stepper: the stepper whose inputs the variables are.
    names: the variables weighed, each one of the stepper's inputs.

  Returns:
    The weighting; it refuses a variable not among `names`.

  Raises:
    ValueError: one of `names` is not an input on one of the layouts.
  """
  areas = stepper.cell_areas
  constants: dict[str, float | cx.Field] = {}
  for name in names:
    coordinate = _coordinate_of(stepper, name)
    values = _on_layout(areas, coordinate, name).astype(np.float32)
    constants[name] = cx.field(values, coordinate)
  return weighting.PerVariableWeighting.from_constants(constants)


def unstructured_mesh_ocean_mask_weighting(
    stepper: stepper_lib.OceanStepper,
    names: Collection[str],
    *,
    level: int | None = None,
) -> weighting.PerVariableWeighting:
  """Weighs the cells of `names` that hold ocean by one, the rest by zero.

  Args:
    stepper: the stepper whose inputs the variables are (`ocean_mask`).
    names: the variables weighed, each one of the stepper's inputs.
    level: if given, the level, from 0 at the top, whose cells alone weigh.

  Returns:
    The weighting; it refuses a variable not among `names`.

  Raises:
    ValueError: one of `names` is not an input on one of the layouts, holds
      no ocean (on `level`), or lies on no levels while `level` is given;
      or `level` is not one of the stepper's levels.
  """
  levels = _levels(stepper).shape[0]
  if level is not None and (
      # a config's level is a plain int; a bool is an int to Python
      isinstance(level, bool)
      or level not in range(levels)
  ):
    raise ValueError(
        f'the level must be one of the {levels} levels, from 0, not {level!r}'
    )
  masks = stepper.ocean_mask
  constants: dict[str, float | cx.Field] = {}
  for name in names:
    coordinate = _coordinate_of(stepper, name)
    mask = _on_layout(masks, coordinate, name).astype(np.float32)
    if level is not None:
      if coordinates.LEVELS not in coordinate.dims:
        raise ValueError(f'{name!r} lies on no levels, so not on level {level}')
      mask = mask * (np.arange(levels) == level)
    if not mask.any():
      raise ValueError(f'{name!r} holds no ocean on level {level}')
    constants[name] = cx.field(mask, coordinate)
  return weighting.PerVariableWeighting.from_constants(constants)


def _wet_levels(stepper: stepper_lib.OceanStepper) -> int:
  """The number of levels, from the top, that hold ocean anywhere.

  The levels below them hold none, such as the one fesom-jax pads its layers
  with.

  Raises:
    ValueError: a level holds ocean below one that holds none anywhere, as
      no ocean's columns do.
  """
  wet = np.asarray(stepper.ocean_mask[coordinates.NODES].data).any(axis=0)
  count = int(wet.sum())
  if not wet[:count].all():
    raise ValueError(
        f'levels {np.flatnonzero(~wet[:count]).tolist()} hold no ocean, but'
        ' levels below them do'
    )
  return count


def _is_number(value) -> bool:
  # A config's weights arrive as plain Python or NumPy values, not as a type
  # of ours; a bool is an int to Python, but never a weight.
  return not isinstance(value, bool) and isinstance(
      value, (int, float, np.integer, np.floating)
  )


def unstructured_mesh_variable_scaler(
    stepper: stepper_lib.OceanStepper,
    variable_weights: Mapping[str, float | Sequence[float]],
) -> scaling.PerVariableScaler:
  """terrax's `PerVariableScaler` of each variable's weight.

  terrax's `PerVariableScaler.from_constants`, given weights per level as a
  config gives them, for the levels that hold ocean (`_wet_levels`); the
  levels below, which hold none, are scaled by zero.

  Args:
    stepper: the stepper whose inputs the variables are.
    variable_weights: each variable's weight on its statistic, such as its
      squared error: a positive, finite number, or for a variable on the
      levels, a sequence of them, one for each level that holds ocean, from
      the top.

  Returns:
    The scaler.

  Raises:
    ValueError: naming a variable whose weight is not a positive, finite
      number, or a sequence of them, one for each level that holds ocean of
      a variable on the levels.
  """
  levels = _levels(stepper)
  wet = _wet_levels(stepper)
  constants: dict[str, float | cx.Field] = {}
  for name, weight in variable_weights.items():
    # a config gives a weight per level as a list or tuple; a string, also a
    # Sequence, fails `_is_number` below
    per_level = isinstance(weight, Sequence)
    values = list(weight) if per_level else [weight]
    if not values or not all(_is_number(value) for value in values):
      raise ValueError(
          f'the weight of {name!r} must be a number or one per level, not'
          f' {weight!r}'
      )
    array = np.asarray(values, np.float64)
    if not (np.isfinite(array).all() and (array > 0).all()):
      raise ValueError(
          f'the weight of {name!r} must be positive and finite, not {weight}'
      )
    if not per_level:
      constants[name] = float(values[0])
      continue
    if coordinates.LEVELS not in _coordinate_of(stepper, name).dims:
      raise ValueError(f'{name!r} has a weight per level, but lies on none')
    if len(values) != wet:
      raise ValueError(
          f'{name!r} has weights for {len(values)} levels, not the {wet}'
          ' that hold ocean'
      )
    padded = np.zeros(levels.shape, np.float32)
    padded[:wet] = values
    constants[name] = cx.field(padded, levels)
  return scaling.PerVariableScaler.from_constants(constants)


def unstructured_mesh_mse(
    stepper: stepper_lib.OceanStepper,
    variable_weights: Mapping[str, float | Sequence[float]],
    *,
    data_key: str,
) -> evaluators.NestedEvaluators:
  """terrax's MSE over the ocean's area, weighted by variable.

  The loss is the sum over `variable_weights` of each variable's squared
  error averaged over the samples and over the ocean's area on its layout
  (`unstructured_mesh_area_weighting` and
  `unstructured_mesh_ocean_mask_weighting`), times its weight. A
  variable with a weight for each level has each level's squared error
  multiplied by that level's weight before the average. Other variables are
  not scored. A target that is NaN, even on land, makes the loss NaN.

  Args:
    stepper: the stepper whose inputs the variables are, on its mesh.
    variable_weights: as `unstructured_mesh_variable_scaler` takes them: the
      weight on each variable's squared error, one over the square of the
      error that counts as one.
    data_key: the key of the forecasts and targets, as the model's
      `data_key`.

  Returns:
    The loss, as terrax's trainer takes it.
  """
  names = tuple(variable_weights)
  aggregator = aggregation.Aggregator(
      dims_to_reduce=DIMS_TO_REDUCE,
      weight_by=[
          unstructured_mesh_area_weighting(stepper, names),
          unstructured_mesh_ocean_mask_weighting(stepper, names),
      ],
      scale_by=[unstructured_mesh_variable_scaler(stepper, variable_weights)],
  )
  return evaluators.NestedEvaluators({
      data_key: evaluators.Evaluator(
          metrics={'mse': deterministic_losses.MSE()},
          aggregators=aggregator,
          getters=transforms.SelectKeys(keys=names),
      )
  })
