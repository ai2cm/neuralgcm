"""Learned corrections of states derived from assimilated data."""

from __future__ import annotations

from collections.abc import Collection, Sequence
import dataclasses

import coordax as cx
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import transforms

_COMPONENT = 'Assimilation correction'
_INPUT_STATE = 'input_state'
_GEOPOTENTIAL = 'geopotential'
_SURFACE_PRESSURE = 'log_surface_pressure'
_WINDS = ('u_component_of_wind', 'v_component_of_wind')


def source_variables(tracers: Sequence[str]) -> tuple[str, ...]:
  """Variables of assimilated data on pressure levels, besides time."""
  return (_GEOPOTENTIAL, 'temperature', *_WINDS, *tracers)


@dataclasses.dataclass
class AssimilationCorrectionConfig:
  """Configuration of a learned correction of an assimilated state.

  A network maps normalized features of each column of the data, on pressure
  levels, to corrections of unit scale of winds, temperature and tracers on
  model levels and of log surface pressure, which are scaled by a scale table
  and added to the state derived from the data.

  Parameters:
    network: Network of each column.
    correction_scales: Name of the model data scale table giving the scale of
      each corrected variable.
    features: Names of model features read besides the data. Features of the
      model state, such as embeddings of it, cannot be read.
    randomness: Random fields only this component reads, as features named
      by the keys.
    shared_randomness: Names of random processes shared with other
      components, read as features.
    timedelta: Timedeltas of the data read, such as `['-6h', '0h']`. Must
      include zero. If None, only data at zero timedelta, without a
      `timedelta` axis.
    input_clip: Normalized features are clipped smoothly to this magnitude.
  """

  network: networks.NetworkSelector
  correction_scales: str
  features: list[str] = dataclasses.field(default_factory=list)
  randomness: dict[str, features_lib.RandomFieldConfig] = dataclasses.field(
      default_factory=dict
  )
  shared_randomness: list[str] = dataclasses.field(default_factory=list)
  timedelta: list[str] | None = None
  input_clip: float = 15.0

  def __post_init__(self):
    features_lib.check_input_names(
        _COMPONENT,
        self.features,
        self.randomness,
        self.shared_randomness,
        reserved=(_INPUT_STATE,),
    )
    timedelta = self.timedelta_coord()
    if timedelta is not None and np.timedelta64(0, 's') not in list(
        timedelta.deltas
    ):
      raise ValueError(
          f'Correction timedelta must include zero, got {self.timedelta}.'
      )

  def check_shared_randomness(
      self, source: str, available: Collection[str]
  ) -> None:
    """Raises if the correction reads shared fields not in `available`.

    Args:
      source: Name of the assimilation source, for error messages.
      available: Names of the model's shared random fields.
    """
    features_lib.check_shared_randomness(
        f'{_COMPONENT} {source!r}', self.shared_randomness, available
    )

  def timedelta_coord(self) -> coordinates.TimeDelta | None:
    """Timedeltas of the data read, if any."""
    if self.timedelta is None:
      return None
    deltas = [timesteps_lib.parse_timedelta(t) for t in self.timedelta]
    return coordinates.TimeDelta(np.array(deltas))

  def build(
      self,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
      levels: coordinates.PressureLevels,
  ) -> features_lib.ColumnNetwork:
    """Builds the correction.

    Args:
      features: Features of the model, by name.
      parts: Parts that the features of the model are built from.
      levels: Pressure levels of the data.

    Returns:
      Correction mapping nondimensional data on `levels`, with `time`, the
      forcing values it reads and samples of random fields to nodal
      corrections keyed by model state variables, with winds as
      `u_component_of_wind` and `v_component_of_wind`.
    """
    timedelta = self.timedelta_coord()
    data_coord = cx.coords.compose(
        *([timedelta] if timedelta is not None else []), levels, parts.grid
    )
    time_shape = parts.state_shapes['time']
    input_shapes = {
        k: cx.shape_struct_field(data_coord)
        for k in source_variables(parts.tracers)
    } | {'time': time_shape}
    input_state = transforms.Sequential([
        transforms.SelectKeys(
            [_GEOPOTENTIAL, 'time'], invert=True, strict=False
        ),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=parts.grids.model,
            compute_grads_transform=parts.gradients,
        ),
    ])
    component_features = features_lib.component_features(
        component=_COMPONENT,
        features=features,
        names=self.features,
        randomness=self.randomness,
        shared_randomness=self.shared_randomness,
        parts=parts,
        own_key=_INPUT_STATE,
        own_inputs=input_state,
        reads_state=False,
    )
    model_levels = parts.grids.levels
    split_axes: dict[str, cx.Coordinate] = {_SURFACE_PRESSURE: cx.Scalar()} | {
        k: model_levels for k in ('temperature', *_WINDS, *parts.tracers)
    }
    return features_lib.column_network(
        features=component_features,
        input_shapes=input_shapes,
        target_split_axes=split_axes,
        network_factory=self.network.column_network_factory(),
        mesh=parts.mesh,
        rngs=parts.rngs,
        independent_axes=(levels,),
        input_clip=self.input_clip,
        out_transform=model_data_lib.standardize_from_normalized(
            parts.data.scale_table(self.correction_scales),
            tuple(split_axes),
            model_levels,
        ),
        result_sharding_schema='vertical',
    )
