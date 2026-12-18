"""Slicing of forcings the caller holds, pending in ai2cm/terrax#8.

terrax names forcings "dynamic inputs" in its arguments, which are kept here.

Copies of the functions that pull request adds beside terrax's
`DynamicInputSlice`. Delete this module and use `terrax.core.dynamic_io` once
terrax has them.
"""

import coordax as cx
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import dynamic_io
from terrax.core import typing


def _missing_key_error(observation_key: str, dynamic_inputs) -> ValueError:
  # TODO(dkochkov): Consider allowing partial updates.
  return ValueError(
      f'Observation key {observation_key!r} not found in dynamic'
      f' inputs: {dynamic_inputs.keys()}'
  )


def _time_and_data(
    inputs: dict[str, cx.Field],
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
) -> tuple[cx.Field, dict[str, cx.Field]]:
  """Returns the times and the checked variables of a dataset."""
  if 'time' not in inputs:
    raise ValueError(
        f'Dynamic inputs under key {observation_key!r} do not have the'
        f" required 'time' variable: {inputs.keys()}"
    )
  time = inputs['time']
  timedelta = cx.coords.extract(time.coordinate, coordinates.TimeDelta)
  data_dict = {}
  for k, c in keys_to_coords.items():
    if k not in inputs:
      # TODO(dkochkov): Consider allowing partial updates.
      raise ValueError(
          f'Key {k!r} not found in dynamic inputs: {inputs.keys()}'
      )
    v = inputs[k]
    v_timedelta = cx.coords.extract(v.coordinate, coordinates.TimeDelta)
    if v_timedelta != timedelta:
      raise ValueError(f'{v.coordinate=} does not contain {timedelta=}.')
    data_coord = cx.coords.replace_axes(v.coordinate, timedelta, cx.Scalar())
    if data_coord != c:
      raise ValueError(
          f'Coordinate mismatch for key {k!r}: {data_coord=} !='
          f' expected_coord={c}'
      )
    data_dict[k] = v
  return time, data_dict


def _slice(
    available_time: cx.Field, data: dict[str, cx.Field], time: cx.Field
) -> typing.Fields:
  """Returns `data` at the most recent of `available_time` for `time`."""
  outputs = {}
  for k, v in data.items():
    field_index_fn = cx.cmap(dynamic_io.slice_data_by_time)
    outputs[k] = field_index_fn(
        time, available_time.untag('timedelta'), v.untag('timedelta')
    )
  return outputs


def sliced_dynamic_inputs(
    dynamic_inputs: dict[str, dict[str, cx.Field]],
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
    time: cx.Field,
) -> typing.Fields:
  """Returns variables of a dataset of dynamic inputs at the specified time.

  Gives what a `DynamicInputSlice` of `keys_to_coords` and `observation_key`
  returns for `time` after `update_dynamic_inputs(dynamic_inputs)`, for a
  caller that holds the dynamic inputs itself.

  Args:
    dynamic_inputs: Datasets by observation key.
    observation_key: Key of the dataset to slice.
    keys_to_coords: Coordinates of the variables to return, without the
      `timedelta` axis of the dataset.
    time: The time to slice at.

  Returns:
    Each variable at the most recent time of the dataset that is not after
    `time`, or at the first time of the dataset if `time` precedes it.
  """
  if observation_key not in dynamic_inputs:
    raise _missing_key_error(observation_key, dynamic_inputs)
  available_time, data = _time_and_data(
      dynamic_inputs[observation_key], observation_key, keys_to_coords
  )
  return _slice(available_time, data, time)


def dynamic_inputs_spec(
    observation_key: str,
    keys_to_coords: dict[str, cx.Coordinate],
    optional: bool = False,
) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
  """Returns the specification of the data `sliced_dynamic_inputs` reads.

  Args:
    observation_key: Key of the dataset.
    keys_to_coords: Coordinates of the variables read, without the
      `timedelta` axis of the dataset.
    optional: Whether the specification allows the dataset to be absent.
      `sliced_dynamic_inputs` still raises for an absent dataset; a caller
      that allows absence must handle it before slicing.

  Returns:
    Specification of the variables and of `time`, by observation key.
  """
  wrap = data_specs.OptionalSpec if optional else lambda c: c
  specs: dict[str, cx.Coordinate | data_specs.CoordLikeSpec] = {
      k: wrap(data_specs.CoordSpec.with_any_timedelta(v))
      for k, v in keys_to_coords.items()
  }
  specs['time'] = wrap(data_specs.CoordSpec.with_any_timedelta(cx.Scalar()))
  return {observation_key: specs}
