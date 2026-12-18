"""Initial model state from input datasets."""

from __future__ import annotations

import abc
from collections.abc import Mapping, Sequence
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
from neuralgcm.base import operator_utils
from neuralgcm.base import time_utils
from neuralgcm.plus import assimilation as assimilation_lib
from neuralgcm.plus import build_context
from neuralgcm.plus import components as components_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import forcings as forcings_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_units
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
import numpy as np
from terrax.atmosphere import state_conversion
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import transforms

State = dict[str, cx.Field]
Forcings = forcings_lib.Forcings
Samples = random_fields_lib.Samples
InputsSpec = dict[str, dict[str, data_specs.CoordSpec]]


def _time_spec() -> data_specs.CoordSpec:
  return data_specs.CoordSpec.with_any_timedelta(
      cx.Scalar(), optional_timedelta=True
  )


class Initializer(nnx.Module, abc.ABC):
  """Computes initial nondimensional prognostics from input datasets."""

  @property
  @abc.abstractmethod
  def selected_by(self) -> tuple[str, ...]:
    """Keys of datasets whose presence in inputs selects this initializer."""

  @property
  @abc.abstractmethod
  def inputs_spec(self) -> InputsSpec:
    """Specs of the variables read from each dataset in `selected_by`."""

  @property
  @abc.abstractmethod
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    """The forcing variables that learned components read."""

  @property
  @abc.abstractmethod
  def random_fields(self) -> tuple[str, ...]:
    """Names of the random fields whose samples learned components read."""

  @abc.abstractmethod
  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      samples: Samples,
  ) -> State:
    """Returns nondimensional prognostics, including `time`.

    Args:
      inputs: Input datasets.
      forcings: Forcing datasets read by learned components. The
        initializer slices them, since the time of the initial state is
        read from `inputs`.
      samples: Samples of `random_fields`, by name.
    """


@final
class PrognosticsInitializer(Initializer):
  """Reads prognostics directly from a dataset of model state.

  The dataset `data_key` holds prognostics in physical units and
  `'nondim_' + data_key` holds them in simulation units; exactly one of them
  must be given. Fields are taken at zero timedelta.
  """

  def __init__(
      self,
      *,
      data_key: str,
      template: Mapping[str, cx.Coordinate],
      units: model_units.ModelUnits,
      mesh: parallelism.Mesh,
  ):
    """Initializes the initializer.

    Args:
      data_key: Key of the dataset in physical units.
      template: Coordinates of every prognostic other than `time`.
      units: Units of the model.
      mesh: Mesh constraining the sharding of the prognostics.
    """
    self.data_key = data_key
    self.template = dict(template)
    self.units = units
    self.mesh = mesh

  @property
  def selected_by(self) -> tuple[str, ...]:
    return (self.data_key, model_units.NONDIM_PREFIX + self.data_key)

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    return ()

  @property
  def random_fields(self) -> tuple[str, ...]:
    return ()

  @property
  def inputs_spec(self) -> InputsSpec:
    spec = {
        k: data_specs.CoordSpec.with_any_timedelta(c, optional_timedelta=True)
        for k, c in self.template.items()
    }
    return {k: spec | {'time': _time_spec()} for k in self.selected_by}

  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      samples: Samples,
  ) -> State:
    del forcings, samples  # Unused.
    keys = [k for k in self.selected_by if k in inputs]
    if len(keys) != 1:
      raise ValueError(
          f'Expected exactly one of {list(self.selected_by)} in inputs, got'
          f' {list(inputs)}.'
      )
    [key] = keys
    dataset = inputs[key]
    names = [*self.template, 'time']
    if missing := [k for k in names if k not in dataset]:
      raise ValueError(
          f'Prognostic variables {missing} not found in {key!r} with'
          f' variables {list(dataset)}.'
      )
    prognostics = {
        k: time_utils.select_zero_timedelta(dataset[k]) for k in names
    }
    time = prognostics.pop('time')
    if key == self.data_key:
      prognostics = self.units.nondimensionalize(prognostics)
    prognostics_lib.check_coordinates(
        prognostics, self.template, 'Prognostic variable'
    )
    prognostics = self.mesh.with_sharding_constraint(prognostics, 'vertical')
    return prognostics | {'time': time}


@final
class AssimilationInitializer(Initializer):
  """Derives prognostics from data on pressure levels, with a correction.

  Temperature, winds, geopotential and tracers are read from the dataset
  `data_key` on the model's lon-lat grid, selected at the pressure levels of
  the source, nondimensionalized and converted to the model state, which
  derives surface pressure from geopotential and orography. An optional
  learned correction, computed from the nondimensional inputs, is added to the
  state. Finally the highest total wavenumber is clipped.
  """

  def __init__(
      self,
      *,
      data_key: str,
      levels: coordinates.PressureLevels,
      tracers: Sequence[str],
      grids: grids_lib.ModelGrids,
      orography: orographies.ModalOrography,
      units: model_units.ModelUnits,
      correction: components_lib.Component | None,
      correction_timedelta: coordinates.TimeDelta | None,
  ):
    """Initializes the initializer.

    Args:
      data_key: Key of the dataset holding the source data.
      levels: Pressure levels of the source, a subset of those in the data.
      tracers: Names of tracers in the model state.
      grids: Grids of the model, whose lon-lat grid the data must be on.
      orography: Orography of the model grid.
      units: Units of the model.
      correction: Maps nondimensional inputs on `levels`, plus `time`, the
        forcing values it reads and samples of its random fields to nodal
        corrections keyed by model state variables, except that wind
        corrections are given as `u_component_of_wind` and
        `v_component_of_wind` and converted to divergence and vorticity.
      correction_timedelta: Timedeltas of the inputs passed to `correction`,
        which must include 0 and must all be present in the data. If None,
        `correction` receives inputs at zero timedelta without a `timedelta`
        axis.
    """
    if correction_timedelta is not None:
      if correction is None:
        raise ValueError('correction_timedelta requires a correction.')
      if np.timedelta64(0, 's') not in correction_timedelta.deltas:
        raise ValueError(
            'correction_timedelta must include 0, got'
            f' {correction_timedelta.deltas}.'
        )
    self.data_key = data_key
    self.levels = levels
    self.tracers = tuple(tracers)
    self.grids = grids
    self.orography = orography
    self.units = units
    self.correction = correction
    self.correction_timedelta = correction_timedelta
    self.to_modal_with_div_curl = atm_transforms.ToModalWithDivCurl(grids.model)
    self.clip = transforms.ClipWavenumbers.for_grids(
        grids.model.ylm_grid, wavenumbers_to_clip=1, skip_missing=True
    )

  @property
  def selected_by(self) -> tuple[str, ...]:
    return (self.data_key,)

  @property
  def _variables(self) -> tuple[str, ...]:
    """Names of the variables read on pressure levels."""
    return (
        'geopotential',
        'temperature',
        'u_component_of_wind',
        'v_component_of_wind',
        *self.tracers,
    )

  @property
  def inputs_spec(self) -> InputsSpec:
    [level_dim] = self.levels.dims
    # The data may hold more pressure levels than the source selects.
    rules = {level_dim: data_specs.AxisMatchRules.SUPERSET}
    volume = cx.coords.compose(self.levels, self.grids.model.lon_lat_grid)
    if self.correction_timedelta is None:
      spec = data_specs.CoordSpec.with_any_timedelta(
          volume, rules, optional_timedelta=True
      )
    else:
      spec = data_specs.CoordSpec.with_given_timedelta(
          volume, self.correction_timedelta.deltas, rules
      )
    specs = {k: spec for k in self._variables}
    return {self.data_key: specs | {'time': _time_spec()}}

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    return () if self.correction is None else self.correction.forcing_reads

  @property
  def random_fields(self) -> tuple[str, ...]:
    return () if self.correction is None else self.correction.random_fields

  @property
  def _mesh(self) -> parallelism.Mesh:
    return self.grids.model.mesh

  def _read(self, inputs: dict[str, State]) -> State:
    dataset = inputs[self.data_key]
    names = [*self._variables, 'time']
    if missing := [k for k in names if k not in dataset]:
      raise ValueError(
          f'Assimilation variables {missing} not found in {self.data_key!r}'
          f' with variables {list(dataset)}.'
      )
    return {k: dataset[k] for k in names}

  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      samples: Samples,
  ) -> State:
    fields = self._read(inputs)
    time = time_utils.select_zero_timedelta(fields.pop('time'))
    if self.correction_timedelta is None:
      fields = {
          k: time_utils.select_zero_timedelta(v) for k, v in fields.items()
      }
    else:
      fields = {
          k: time_utils.select_timedeltas(v, self.correction_timedelta)
          for k, v in fields.items()
      }
    fields = transforms.Sel({self.levels.dims[0]: self.levels})(fields)
    fields = self.units.nondimensionalize(fields)
    # The state is derived from inputs at zero timedelta.
    current = {
        k: time_utils.select_zero_timedelta(v) for k, v in fields.items()
    }
    current = self._mesh.with_sharding_constraint(current, 'horizontal')
    nodal_state = state_conversion.uvtz_to_primitive_equations(
        inputs=current,
        levels=self.grids.levels,
        # Typed as Orography, but reads only `nodal_orography`, which
        # ModalOrography has too (the reference model ignores this as well).
        orography=self.orography,  # pyrefly: ignore[bad-argument-type]
        sim_units=self.units.sim_units,
    )
    nodal_state = self._mesh.with_sharding_constraint(nodal_state, 'horizontal')
    state = self.to_modal_with_div_curl(nodal_state)
    if self.correction is not None:
      if self.correction_timedelta is None:
        correction_inputs = current
      else:
        correction_inputs = self._mesh.with_sharding_constraint(
            fields, 'horizontal'
        )
      state = self._correct(
          state, correction_inputs | {'time': time}, forcings, samples
      )
    state = self._mesh.with_sharding_constraint(self.clip(state), 'vertical')
    return state | {'time': time}

  def _correct(
      self,
      state: State,
      correction_inputs: State,
      forcings: Forcings,
      samples: Samples,
  ) -> State:
    """Returns `state` plus the correction computed from `correction_inputs`."""
    assert self.correction is not None
    correction = self.correction(
        correction_inputs,
        forcings_lib.sliced_forcings(
            self.correction.forcing_reads, forcings, correction_inputs['time']
        ),
        samples,
    )
    correction = self._mesh.with_sharding_constraint(
        dict(correction), 'vertical'
    )
    uv_keys = {
        self.to_modal_with_div_curl.u_key,
        self.to_modal_with_div_curl.v_key,
    }
    if uv_keys & set(correction):
      # Wind corrections are converted to divergence and vorticity like the
      # uncorrected state, so that they are the exact div/curl of a vector
      # field (in particular with vanishing global means).
      if not uv_keys <= set(correction):
        raise ValueError(
            'Corrections of wind components must include both'
            f' {sorted(uv_keys)}, got {sorted(correction)}.'
        )
      correction = self.to_modal_with_div_curl(correction)
    else:
      to_modal = self.grids.model.to_modal
      correction = {k: to_modal(v) for k, v in correction.items()}
    correction = self._mesh.with_sharding_constraint(correction, 'vertical')
    if unknown := set(correction) - set(state):
      raise ValueError(
          f'Correction keys {sorted(unknown)} are not in the model state with'
          f' keys {sorted(state)}.'
      )
    prognostics_lib.check_coordinates(
        correction,
        {k: v.coordinate for k, v in state.items()},
        'Correction of',
    )
    state = state | {k: state[k] + v for k, v in correction.items()}
    return self._mesh.with_sharding_constraint(state, 'vertical')


@final
class FirstSelectedInitializer(Initializer):
  """Uses the first of several initializers selected by the inputs."""

  def __init__(self, initializers: Sequence[Initializer]):
    """Initializes the initializer.

    Args:
      initializers: Initializers in order of preference.
    """
    selected_by = [k for init in initializers for k in init.selected_by]
    if len(set(selected_by)) != len(selected_by):
      raise ValueError(
          'Initializers must be selected by distinct datasets, got'
          f' {selected_by}.'
      )
    self.initializers = nnx.List(initializers)

  @property
  def selected_by(self) -> tuple[str, ...]:
    return tuple(k for init in self.initializers for k in init.selected_by)

  @property
  def forcing_reads(self) -> tuple[forcings_lib.ForcingRead, ...]:
    return tuple(r for init in self.initializers for r in init.forcing_reads)

  @property
  def random_fields(self) -> tuple[str, ...]:
    names = [n for init in self.initializers for n in init.random_fields]
    return tuple(dict.fromkeys(names))

  @property
  def inputs_spec(self) -> InputsSpec:
    return operator_utils.merge_inputs_specs(
        *(init.inputs_spec for init in self.initializers)
    )

  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      samples: Samples,
  ) -> State:
    for initializer in self.initializers:
      if any(k in inputs for k in initializer.selected_by):
        return initializer(inputs, forcings, samples)
    raise ValueError(
        f'No initialization dataset found in inputs with keys {list(inputs)},'
        ' expected one of'
        f' {[list(init.selected_by) for init in self.initializers]}.'
    )


@dataclasses.dataclass(frozen=True)
class AssimilationCorrection:
  """A built learned correction of an assimilation source.

  Attributes:
    module: Correction, see `AssimilationInitializer`.
    timedelta: Timedeltas of the inputs passed to `module`, if any.
  """

  module: components_lib.Component
  timedelta: coordinates.TimeDelta | None


@dataclasses.dataclass
class AssimilationSourceConfig:
  """Configuration of initialization from data on pressure levels.

  Parameters:
    data_key: Key of the dataset holding the source data.
    pressure_levels: Pressure levels in hPa to use from the data. If None,
      the 37 ERA5 pressure levels.
    correction: Learned correction of the state derived from the data, if
      any.
  """

  data_key: str = 'era5:pressure'
  pressure_levels: list[float] | None = None
  correction: assimilation_lib.AssimilationCorrectionConfig | None = None

  def __post_init__(self):
    if self.data_key.startswith(model_units.NONDIM_PREFIX):
      raise ValueError(
          f'data_key must not start with {model_units.NONDIM_PREFIX!r}, since'
          f' source data is in physical units, got {self.data_key!r}.'
      )
    if self.pressure_levels is not None and not self.pressure_levels:
      raise ValueError('pressure_levels must not be empty; use None for all.')

  def levels(self) -> coordinates.PressureLevels:
    """Pressure levels of the source."""
    if self.pressure_levels is None:
      return coordinates.PressureLevels.with_era5_levels()
    return coordinates.PressureLevels(self.pressure_levels)

  @property
  def random_fields(self) -> list[str]:
    """Names of the model's random fields the correction reads."""
    if self.correction is None:
      return []
    return self.correction.features.random_fields

  def feature_names(
      self, name: str, feature_groups: Mapping[str, Sequence[str]]
  ) -> list[str]:
    """Names of the model features the correction reads.

    Args:
      name: Name of the source in the model, for error messages.
      feature_groups: Names of the features of each of the model's feature
        groups.

    Raises:
      ValueError: If the correction reads a group that is not defined, a
        feature twice or a feature named like its own inputs.
    """
    if self.correction is None:
      return []
    return self.correction.feature_names(name, feature_groups)

  def build_correction(
      self,
      features: dict[str, features_lib.Feature],
      context: build_context.BuildContext,
  ) -> AssimilationCorrection | None:
    """Builds the configured correction, if any."""
    if self.correction is None:
      return None
    return AssimilationCorrection(
        self.correction.build(features, context, self.levels()),
        self.correction.timedelta_coord(),
    )

  def build(
      self,
      *,
      tracers: Sequence[str],
      grids: grids_lib.ModelGrids,
      orography: orographies.ModalOrography,
      units: model_units.ModelUnits,
      correction: AssimilationCorrection | None,
  ) -> AssimilationInitializer:
    """Builds the initializer.

    Args:
      tracers: Names of tracers in the model state.
      grids: Grids of the model.
      orography: Orography of the model grid.
      units: Units of the model.
      correction: Learned correction, see `build_correction`.

    Returns:
      The initializer.
    """
    return AssimilationInitializer(
        data_key=self.data_key,
        levels=self.levels(),
        tracers=tracers,
        grids=grids,
        orography=orography,
        units=units,
        correction=None if correction is None else correction.module,
        correction_timedelta=(
            None if correction is None else correction.timedelta
        ),
    )
