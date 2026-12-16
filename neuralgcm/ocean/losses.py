"""The pieces of a loss on an ocean mesh that terrax's metrics lack.

A terrax loss is an `Evaluator`: a metric such as `MSE`, whose statistic an
`Aggregator` multiplies by its weights (`weight_by`) and scales (`scale_by`),
sums over the reduced dimensions and divides by the sum of the weights. Two
pieces are the mesh's:

  `WetAreaWeighting`     weighs each cell by the area of its water, where
                         terrax's `GridAreaWeighting` knows only regular
                         grids, so that dry cells weigh nothing;
  `per_variable_scaler`  terrax's `PerVariableScaler` of each variable's
                         weight, one number or one per wet level.

`mse_loss` puts them together as a mean squared error over the wet area.

Both weights and scales are pytree metadata of terrax's `Aggregator`, which
jax compares with `==` to decide whether a jitted function holding one can
reuse its program. Each piece compares by value, so that a different
weighting is never taken for an equal one: terrax's `ConstantScaler` of an
array would raise when compared.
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
# The dimensions of the mesh a field may lie on.
_MESH_DIMS = frozenset((
    coordinates.NODES,
    coordinates.ELEMENTS,
    coordinates.LEVELS,
    coordinates.INTERFACES,
))


def wet_levels(areas: stepper_lib.WetAreas) -> int:
  """The number of levels, from the top, that hold water anywhere.

  The levels below them are dry everywhere, such as the one fesom-jax pads
  its layers with.

  Raises:
    ValueError: a level holds water below one that holds none anywhere, as
      no ocean's columns do.
  """
  wet = np.asarray(areas.nodes.data).any(axis=0)
  count = int(wet.sum())
  if not wet[:count].all():
    raise ValueError(
        f'levels {np.flatnonzero(~wet[:count]).tolist()} hold no water, but'
        ' levels below them do'
    )
  return count


@dataclasses.dataclass(unsafe_hash=True)
class WetAreaWeighting(weighting.Weighting):
  """Weighs each cell of an ocean mesh by the area of its water.

  A cell's weight is the area of its water (`WetAreas`), the same on every
  level it holds water and zero where it is dry, as a fraction of the total
  over its layout. A field takes the weights of its layout, from its
  dimensions of the mesh:

    (nodes, levels)     the node columns;
    (elements, levels)  the element columns;
    (nodes,)            the surface nodes, by the node columns' top level.

  A field on any other layout, such as the levels' interfaces, is refused.
  With a `level`, the cells off that level weigh nothing, and the surface
  nodes, on no level, are refused.

  Attributes:
    areas: the areas of the mesh's cells, such as a stepper's `wet_areas`.
    level: if given, the level, from 0 at the top, whose cells alone weigh.
  """

  areas: stepper_lib.WetAreas
  level: int | None = None

  def __post_init__(self):
    if self.level is not None:
      levels = cx.get_coordinate(self.areas.nodes).shape[1]
      if isinstance(self.level, bool) or self.level not in range(levels):
        raise ValueError(
            f'the level must be one of the {levels} levels, from 0, not'
            f' {self.level!r}'
        )
    for layout in self._layouts():
      if not np.asarray(self._areas(layout).data).any():
        raise ValueError(f'the {layout} hold no water on level {self.level}')

  def _layouts(self) -> tuple[str, ...]:
    surface = () if self.level is not None else ('surface nodes',)
    return ('node columns', 'element columns') + surface

  def _areas(self, layout: str) -> cx.Field:
    """The areas of `layout`'s cells, zero off `level`."""
    if layout == 'surface nodes':
      return cx.field(
          np.asarray(self.areas.nodes.data)[:, 0],
          cx.get_coordinate(self.areas.nodes).axes[0],
      )
    field = (
        self.areas.nodes if layout == 'node columns' else self.areas.elements
    )
    areas = np.asarray(field.data)
    if self.level is not None:
      areas = np.where(np.arange(areas.shape[1]) == self.level, areas, 0.0)
    return cx.field(areas, cx.get_coordinate(field))

  def weights(
      self,
      field: cx.Field,
      field_name: str | None = None,
      context: dict[str, cx.Field] | None = None,
  ) -> cx.Field:
    """The weights of `field`'s layout, fractions of its total area.

    Args:
      field: a statistic on one of the layouts, with any other dimensions
        (samples, lead times) besides.
      field_name: the variable's name, for the error.
      context: unused; a statistic always carries its mesh dimensions.

    Returns:
      The weights, in single precision, on `field`'s dimensions of the mesh.

    Raises:
      ValueError: `field` is on none of the layouts.
    """
    del context  # unused
    on = set(field.dims) & _MESH_DIMS
    for layout in self._layouts():
      areas = self._areas(layout)
      if set(areas.dims) == on:
        values = np.asarray(areas.data)
        return cx.field(
            (values / values.sum()).astype(np.float32),
            cx.get_coordinate(areas),
        )
    raise ValueError(
        f'{field_name!r} lies on {sorted(map(str, on))} of the mesh, which'
        ' has weights'
        f' only for the {", ".join(self._layouts())}'
    )


@dataclasses.dataclass(unsafe_hash=True)
class LevelScaler(scaling.ScaleFactor):
  """Scales each level of a field by its own number.

  Attributes:
    scales_by_level: one number for each level, from the top.
  """

  scales_by_level: tuple[float, ...]

  def scales(
      self,
      field: cx.Field,
      field_name: str | None = None,
      context: dict[str, cx.Field] | None = None,
  ) -> cx.Field:
    """`scales_by_level` on `field`'s levels.

    Raises:
      ValueError: `field` is not on levels, or not on as many as there are
        scales.
    """
    del context  # unused
    if coordinates.LEVELS not in field.dims:
      raise ValueError(
          f'{field_name!r} has a scale for each level, but lies on no levels'
          f' ({field.dims})'
      )
    levels = field.axes[coordinates.LEVELS]
    if levels.shape != (len(self.scales_by_level),):
      raise ValueError(
          f'{field_name!r} lies on {levels.shape[0]} levels, but has scales'
          f' for {len(self.scales_by_level)}'
      )
    return cx.field(np.asarray(self.scales_by_level, np.float32), levels)


def _is_number(value) -> bool:
  # A config's weights arrive as plain Python or NumPy values, not as a type
  # of ours; a bool is an int to Python, but never a weight.
  return not isinstance(value, bool) and isinstance(
      value, (int, float, np.integer, np.floating)
  )


def per_variable_scaler(
    variable_weights: Mapping[str, float | Sequence[float]],
    areas: stepper_lib.WetAreas,
) -> scaling.PerVariableScaler:
  """terrax's `PerVariableScaler` of each variable's weight.

  As terrax's `PerVariableScaler.from_constants`, but taking weights per
  level as a config gives them, for the levels that hold water. The levels
  below them, dry everywhere, scale by zero, since they weigh nothing.

  Args:
    variable_weights: each variable's weight on its statistic, such as its
      squared error: a positive, finite number, or for a variable on the
      levels, a sequence of them, one for each level that holds water, from
      the top.
    areas: the areas of the mesh's cells, whose levels a sequence is for.

  Returns:
    The scaler. A variable with a sequence is refused, when scaled, if it is
    not on the levels.

  Raises:
    ValueError: naming a variable whose weight is not a positive, finite
      number, or a sequence of them, one for each level that holds water.
  """
  levels = cx.get_coordinate(areas.nodes).shape[1]
  wet = wet_levels(areas)
  scalers: dict[str, scaling.ScaleFactor] = {}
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
    if per_level and len(values) != wet:
      raise ValueError(
          f'{name!r} has weights for {len(values)} levels, not the {wet}'
          ' that hold water'
      )
    if per_level:
      padded = tuple(float(value) for value in values) + (0.0,) * (levels - wet)
      scalers[name] = LevelScaler(padded)
    else:
      scalers[name] = scaling.ConstantScaler(
          cx.field(np.float32(values[0])), skip_missing=False
      )
  return scaling.PerVariableScaler(scalers)


def mse_loss(
    stepper: stepper_lib.OceanStepper,
    variable_weights: Mapping[str, float | Sequence[float]],
    *,
    data_key: str,
) -> evaluators.NestedEvaluators:
  """The mean squared error over the wet area, weighted by variable.

  The loss is the sum over `variable_weights` of each variable's squared
  error averaged over the samples and over the wet area of its layout
  (`WetAreaWeighting`), times its weight. A variable with a weight for each
  level has each level's squared error multiplied by that level's weight
  before the average. Other variables are not scored. A target that is NaN,
  even on a dry cell, makes the loss NaN.

  Args:
    stepper: the stepper whose mesh the forecasts are on (`wet_areas`).
    variable_weights: as `per_variable_scaler` takes them: the weight on each
      variable's squared error, one over the square of the error that counts
      as one.
    data_key: the key of the forecasts and targets, as the model's
      `data_key`.

  Returns:
    The loss, as terrax's trainer takes it.
  """
  areas = stepper.wet_areas
  aggregator = aggregation.Aggregator(
      dims_to_reduce=DIMS_TO_REDUCE,
      weight_by=[WetAreaWeighting(areas)],
      scale_by=[per_variable_scaler(variable_weights, areas)],
  )
  return evaluators.NestedEvaluators({
      data_key: evaluators.Evaluator(
          metrics={'mse': deterministic_losses.MSE()},
          aggregators=aggregator,
          getters=transforms.SelectKeys(keys=tuple(variable_weights)),
      )
  })
