"""A loss on an unstructured ocean mesh, built from terrax's pieces.

A terrax loss is an `Evaluator`: a metric such as `MSE`, whose statistic an
`Aggregator` multiplies by its weightings (`weight_by`) and scales
(`scale_by`), sums over the reduced dimensions and divides by the sum of the
weights. terrax's `GridAreaWeighting` knows only longitude-latitude grids, and
its `CoordinateMaskWeighting` masks whole coordinate values, such as a level,
not single cells. This module adds, in terrax's style, weightings and a
scaler for an unstructured mesh, from the stepper's `cell_areas` and
`ocean_mask`:

  `UnstructuredMeshAreaWeighting`       each cell by its area, the mesh's
                                        counterpart of `GridAreaWeighting`;
  `UnstructuredMeshOceanMaskWeighting`  each cell by one where it holds ocean
                                        and zero elsewhere, or on one level
                                        alone;
  `UnstructuredMeshPerVariableScaler`   each variable by one weight, or one
                                        per level that holds ocean.

As `GridAreaWeighting` does, the weightings take their values from the
dimensions of the field they weigh: a field on the node or element columns and
their levels takes the columns' values as they are, and a field on the columns
alone, such as the sea-surface height, takes their top level's. Together they
make a mean over the ocean's area; either alone, a mean over every cell's
area, or over the ocean's cells counted alike. `unstructured_mesh_mse` puts
the three together as a loss.

The weightings and scaler hold arrays, which cannot be compared, as terrax's
`ConstantWeighting` does. An `Aggregator` holding one is jax pytree metadata,
so a jitted function must close over it, as terrax's and `neuralgcm.plus`'s
trainers do, rather than take it as an argument.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses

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

_COLUMNS = (coordinates.NODES, coordinates.ELEMENTS)


def _as_float32(by_columns: Mapping[str, cx.Field]) -> dict[str, cx.Field]:
  """Each layout's values as float32, on the host."""
  return {
      columns: cx.field(
          np.asarray(by_columns[columns].data, np.float32),
          cx.get_coordinate(by_columns[columns]),
      )
      for columns in _COLUMNS
  }


def _on_layout(
    by_columns: Mapping[str, cx.Field],
    field: cx.Field,
    skip_missing: bool,
) -> cx.Field:
  """The values of `by_columns` for the cells `field` lies on.

  Raises:
    ValueError: `field` lies on neither the node nor the element columns and
      `skip_missing` is False.
  """
  for columns in _COLUMNS:
    if columns in field.dims:
      values = by_columns[columns]
      if coordinates.LEVELS in field.dims:
        return values
      return cx.field(np.asarray(values.data)[:, 0], values.axes[columns])
  if skip_missing:
    return cx.field(1.0)
  raise ValueError(
      f'a field on {field.dims} lies on neither the node nor element columns'
  )


@dataclasses.dataclass
class UnstructuredMeshAreaWeighting(weighting.Weighting):
  """Weighting that returns the area of each cell of an unstructured mesh.

  Attributes:
    cell_areas: each layout's cell areas, as `OceanStepper.cell_areas`.
    skip_missing: if True, a field on neither the node nor the element
      columns is weighed by 1.0; otherwise it is refused. False by default,
      unlike terrax's weightings, so that a field off the mesh is not
      averaged as if each of its values were one cell.
  """

  cell_areas: Mapping[str, cx.Field]
  skip_missing: bool = False

  def __post_init__(self):
    self._areas = _as_float32(self.cell_areas)

  def weights(
      self,
      field: cx.Field,
      field_name: str | None = None,
      context: dict[str, cx.Field] | None = None,
  ) -> cx.Field:
    """Returns the areas of the cells `field` lies on."""
    del field_name, context  # unused.
    return _on_layout(self._areas, field, self.skip_missing)


@dataclasses.dataclass
class UnstructuredMeshOceanMaskWeighting(weighting.Weighting):
  """Weighting that returns one where a cell holds ocean, zero elsewhere.

  Attributes:
    ocean_mask: each layout's mask, as `OceanStepper.ocean_mask`.
    level: if given, the level, from 0 at the top, whose cells alone weigh;
      a field on no levels is then refused.
    skip_missing: as `UnstructuredMeshAreaWeighting.skip_missing`.

  Raises:
    ValueError: on construction, if `level` is not one of the mask's levels
      or a layout holds no ocean on it.
  """

  ocean_mask: Mapping[str, cx.Field]
  level: int | None = None
  skip_missing: bool = False

  def __post_init__(self):
    masks = _as_float32(self.ocean_mask)
    if self.level is not None:
      levels = masks[coordinates.NODES].axes[coordinates.LEVELS].shape[0]
      # a config's level is a plain int; a bool is an int to Python
      if isinstance(self.level, bool) or self.level not in range(levels):
        raise ValueError(
            f'the level must be one of the {levels} levels, from 0, not'
            f' {self.level!r}'
        )
      on_level = np.arange(levels) == self.level
      for columns, mask in masks.items():
        values = np.asarray(mask.data) * on_level
        if not values.any():
          raise ValueError(f'the {columns} hold no ocean on level {self.level}')
        masks[columns] = cx.field(values, cx.get_coordinate(mask))
    self._masks = masks

  def weights(
      self,
      field: cx.Field,
      field_name: str | None = None,
      context: dict[str, cx.Field] | None = None,
  ) -> cx.Field:
    """Returns the mask of the cells `field` lies on."""
    del context  # unused.
    if self.level is not None and coordinates.LEVELS not in field.dims:
      raise ValueError(
          f'{field_name!r} lies on no levels, so not on level {self.level}'
      )
    return _on_layout(self._masks, field, self.skip_missing)


def _wet_levels(ocean_mask: Mapping[str, cx.Field]) -> int:
  """The number of levels, from the top, that hold ocean anywhere.

  The levels below them hold none, such as the one fesom-jax pads its layers
  with.

  Raises:
    ValueError: a level holds ocean below one that holds none anywhere, as
      no ocean's columns do.
  """
  wet = np.asarray(ocean_mask[coordinates.NODES].data).any(axis=0)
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


@dataclasses.dataclass
class UnstructuredMeshPerVariableScaler(scaling.ScaleFactor):
  """ScaleFactor that returns each variable's weight, or its weight by level.

  terrax's `PerVariableScaler` of `ConstantScaler`s, given weights as a config
  gives them: one per variable, or for a variable on the levels, one for each
  level that holds ocean, from the top. The levels below, which hold none,
  are scaled by zero.

  Attributes:
    variable_weights: each variable's weight on its statistic, such as its
      squared error: a positive, finite number, or a sequence of them, one
      for each level that holds ocean.
    ocean_mask: the mesh's mask, as `OceanStepper.ocean_mask`, which gives
      the levels that hold ocean.

  Raises:
    ValueError: on construction, naming a variable whose weight is not a
      positive, finite number or one for each level that holds ocean; on
      scaling, a variable with a weight per level whose field lies on no
      levels.
  """

  variable_weights: Mapping[str, float | Sequence[float]]
  ocean_mask: Mapping[str, cx.Field]

  def __post_init__(self):
    levels = self.ocean_mask[coordinates.NODES].axes[coordinates.LEVELS]
    wet = _wet_levels(self.ocean_mask)
    scalers: dict[str, scaling.ScaleFactor] = {}
    for name, weight in self.variable_weights.items():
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
        scalers[name] = scaling.ConstantScaler(cx.field(float(values[0])))
        continue
      if len(values) != wet:
        raise ValueError(
            f'{name!r} has weights for {len(values)} levels, not the {wet}'
            ' that hold ocean'
        )
      padded = np.zeros(levels.shape, np.float32)
      padded[:wet] = values
      # refuses a field on no levels, which would otherwise be scaled by one
      scalers[name] = scaling.ConstantScaler(
          cx.field(padded, levels), skip_missing=False
      )
    self._scaler = scaling.PerVariableScaler(scalers_by_name=scalers)

  def scales(  # pyrefly: ignore[bad-override]
      self,
      field: cx.Field,
      field_name: str | None = None,
      context: dict[str, cx.Field] | None = None,
  ) -> cx.Field | float:
    """Returns the weight of `field_name`, on the levels if given per level."""
    # The return type is that of terrax's `PerVariableScaler.scales`, which
    # this delegates to and which widens `ScaleFactor.scales` the same way.
    return self._scaler.scales(field, field_name, context)


def unstructured_mesh_mse(
    stepper: stepper_lib.OceanStepper,
    variable_weights: Mapping[str, float | Sequence[float]],
    *,
    data_key: str,
) -> evaluators.NestedEvaluators:
  """terrax's MSE over the ocean's area, weighted by variable.

  The loss is the sum over `variable_weights` of each variable's squared
  error averaged over the samples and over the ocean's area on its layout
  (`UnstructuredMeshAreaWeighting` and `UnstructuredMeshOceanMaskWeighting`),
  times its weight. A variable with a weight for each level has each level's
  squared error multiplied by that level's weight before the average. Other
  variables are not scored. A target that is NaN, even on land, makes the
  loss NaN.

  Args:
    stepper: the stepper whose inputs the variables are, on its mesh.
    variable_weights: as `UnstructuredMeshPerVariableScaler` takes them: the
      weight on each variable's squared error, one over the square of the
      error that counts as one.
    data_key: the key of the forecasts and targets, as the model's
      `data_key`.

  Returns:
    The loss, as terrax's trainer takes it.

  Raises:
    ValueError: one of `variable_weights` is not one of the stepper's inputs,
      or has a weight `UnstructuredMeshPerVariableScaler` refuses.
  """
  names = tuple(variable_weights)
  unknown = sorted(set(names) - set(stepper.input_coordinates))
  if unknown:
    raise ValueError(
        f'{unknown} are not among the stepper inputs,'
        f' {sorted(stepper.input_coordinates)}'
    )
  aggregator = aggregation.Aggregator(
      dims_to_reduce=DIMS_TO_REDUCE,
      weight_by=[
          UnstructuredMeshAreaWeighting(stepper.cell_areas),
          UnstructuredMeshOceanMaskWeighting(stepper.ocean_mask),
      ],
      scale_by=[
          UnstructuredMeshPerVariableScaler(
              variable_weights, stepper.ocean_mask
          )
      ],
  )
  return evaluators.NestedEvaluators({
      data_key: evaluators.Evaluator(
          metrics={'mse': deterministic_losses.MSE()},
          aggregators=aggregator,
          getters=transforms.SelectKeys(keys=names),
      )
  })
