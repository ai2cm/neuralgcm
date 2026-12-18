"""Networks applied to each column of normalized features."""

from __future__ import annotations

from collections.abc import Collection, Sequence
import re

import coordax as cx
from flax import nnx
from terrax.core import learned_transforms
from terrax.core import parallelism
from terrax.core import towers
from terrax.core import transforms
from terrax.core import typing

_HORIZONTAL_DIMS = ('longitude', 'latitude')


def stream_norm(
    feature_shapes: dict[str, cx.Field],
    independent_axes: tuple[cx.Coordinate, ...],
    skip: Collection[str] = (),
) -> transforms.StreamNorm:
  """Normalizes features by statistics accumulated over training data.

  Args:
    feature_shapes: Shapes of the features to normalize.
    independent_axes: Axes along which statistics are separate, e.g. levels.
    skip: Keys of features left unnormalized.

  Returns:
    The normalization.
  """
  exclude = None
  if skip:
    exclude = '^(' + '|'.join(re.escape(k) for k in sorted(skip)) + ')$'
  return transforms.StreamNorm.for_inputs_struct(
      inputs_struct=feature_shapes,
      independent_axes=independent_axes,
      epsilon=1e-11,
      exclude_regex=exclude,
      skip_unspecified=True,
  )


def concat_dims(
    feature_shapes: dict[str, cx.Field],
    levels: cx.Coordinate | None = None,
) -> tuple[str, ...]:
  """Feature dimensions folded into a column network's input channels.

  Every dimension other than the horizontal ones, which the network is
  repeated over, and `levels`, if the network operates along levels.
  """
  for name, f in feature_shapes.items():
    if len(f.named_dims) != len(f.dims):
      raise ValueError(
          f'Feature {name!r} has unnamed dimensions, dims: {f.dims}.'
      )
  kept = set(_HORIZONTAL_DIMS) | set(levels.dims if levels else ())
  return tuple(
      sorted({d for f in feature_shapes.values() for d in f.named_dims} - kept)
  )


def normalized_column_network(
    *,
    input_shapes: dict[str, cx.Field],
    raw_features: typing.Transform,
    target_split_axes: dict[str, cx.Coordinate],
    network_factory: towers.ForwardTowerFactory,
    mesh: parallelism.Mesh,
    rngs: nnx.Rngs,
    skip_normalization: Collection[str] = (),
    independent_axes: tuple[cx.Coordinate, ...] = (),
    levels: cx.Coordinate | None = None,
    post_norm_transforms: Sequence[typing.Transform] = (),
    out_transform: typing.Transform | None = None,
    result_sharding_schema: str = 'vertical',
) -> learned_transforms.ForwardTowerTransform:
  """A column network reading normalized features of its inputs.

  Args:
    input_shapes: Shapes of the network's inputs.
    raw_features: Maps inputs to features.
    target_split_axes: Output names and the axes each output spans.
    network_factory: Builds the network from input and output sizes.
    mesh: Mesh of the model.
    rngs: Random number generators for parameter initialization.
    skip_normalization: Keys of features that are not normalized.
    independent_axes: Axes along which normalization statistics are separate.
    levels: Levels the network operates along, as a CNN along levels does,
      rather than folded into its input channels.
    post_norm_transforms: Transforms of normalized features, e.g. a clip.
    out_transform: Transform of the network's outputs.
    result_sharding_schema: Sharding of outputs.

  Returns:
    The network, as a terrax `ForwardTowerTransform`.
  """
  feature_shapes = raw_features.output_shapes(input_shapes)
  norm = stream_norm(feature_shapes, independent_axes, skip_normalization)
  return learned_transforms.ForwardTowerTransform.build_using_factories(
      input_shapes=input_shapes,
      target_split_axes=target_split_axes,
      tower_factory=network_factory,
      concat_dims=concat_dims(feature_shapes, levels),
      inputs_transform=transforms.Sequential(
          [raw_features, norm, *post_norm_transforms]
      ),
      out_transform=out_transform or transforms.Identity(),
      feature_sharding_schema='horizontal',
      result_sharding_schema=result_sharding_schema,
      mesh=mesh,
      rngs=rngs,
  )
