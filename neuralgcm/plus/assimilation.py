"""Learned corrections of states derived from assimilated data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses

import coordax as cx
from neuralgcm.plus import build_context
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import networks
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import transforms

COMPONENT = 'Assimilation correction'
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
    features: Model features and random fields read besides the data.
      Features of the model state, such as embeddings of it, cannot be
      read. Random fields are sampled once, for the initial state.
    timedelta: Timedeltas of the data read, such as `['-6h', '0h']`. Must
      include zero. If None, only data at zero timedelta, without a
      `timedelta` axis.
  """

  network: networks.NetworkSelector
  correction_scales: str
  features: components_lib.ComponentFeaturesConfig = dataclasses.field(
      default_factory=components_lib.ComponentFeaturesConfig
  )
  timedelta: list[str] | None = None

  def __post_init__(self):
    self.features.check_reserved(COMPONENT, (_INPUT_STATE,))
    timedelta = self.timedelta_coord()
    if timedelta is not None and np.timedelta64(0, 's') not in list(
        timedelta.deltas
    ):
      raise ValueError(
          f'Correction timedelta must include zero, got {self.timedelta}.'
      )

  def feature_names(
      self, name: str, feature_groups: Mapping[str, Sequence[str]]
  ) -> list[str]:
    """Names of the model features read.

    Args:
      name: Name of the correction's source in the model, for error messages.
      feature_groups: Names of the features of each of the model's feature
        groups.

    Raises:
      ValueError: If a group read is not defined, a feature is read twice or
        a feature has the name of the correction's own inputs.
    """
    return self.features.feature_names(
        f'{COMPONENT} {name!r}', feature_groups, (_INPUT_STATE,)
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
      context: build_context.BuildContext,
      levels: coordinates.PressureLevels,
  ) -> components_lib.ColumnNetwork:
    """Builds the correction.

    Args:
      features: Features of the model, by name.
      context: What the model's components are built from.
      levels: Pressure levels of the data.

    Returns:
      Correction mapping nondimensional data on `levels`, with `time`, the
      forcing values it reads and samples of random fields to nodal
      corrections keyed by model state variables, with winds as
      `u_component_of_wind` and `v_component_of_wind`.
    """
    timedelta = self.timedelta_coord()
    data_coord = cx.coords.compose(
        *([timedelta] if timedelta is not None else []), levels, context.grid
    )
    time_shape = context.state_shapes['time']
    input_shapes = {
        k: cx.shape_struct_field(data_coord)
        for k in source_variables(context.tracers)
    } | {'time': time_shape}
    input_state = transforms.Sequential([
        transforms.SelectKeys(
            [_GEOPOTENTIAL, 'time'], invert=True, strict=False
        ),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=context.grids.model,
            compute_grads_transform=context.gradients,
        ),
    ])
    component_features = components_lib.component_features(
        component=COMPONENT,
        config=self.features,
        features=features,
        context=context,
        own_key=_INPUT_STATE,
        own_inputs=input_state,
        reads_state=False,
    )
    model_levels = context.grids.levels
    split_axes: dict[str, cx.Coordinate] = {
        _SURFACE_PRESSURE: cx.Scalar(),
        **{k: model_levels for k in ('temperature', *_WINDS, *context.tracers)},
    }
    return components_lib.column_network(
        features=component_features,
        input_shapes=input_shapes,
        target_split_axes=split_axes,
        network_factory=self.network.column_network_factory(),
        mesh=context.mesh,
        rngs=context.rngs,
        independent_axes=(levels,),
        input_clip=self.features.input_clip,
        out_transform=model_data_lib.standardize_from_normalized(
            context.data.scale_table(self.correction_scales),
            tuple(split_axes),
            model_levels,
        ),
        result_sharding_schema='vertical',
    )
