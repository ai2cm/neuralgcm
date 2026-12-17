"""Initial model state from input datasets."""

from __future__ import annotations

import abc
from collections.abc import Collection, Mapping, Sequence
import dataclasses
from typing import final

import coordax as cx
from flax import nnx
from neuralgcm.base import operator_utils
from neuralgcm.base import time_utils
from neuralgcm.plus import assimilation as assimilation_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_units
from neuralgcm.plus import physics_step as physics_step_lib
from neuralgcm.plus import shared_values as shared_values_lib
import numpy as np
from terrax.atmosphere import state_conversion
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import data_specs
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import transforms

State = dict[str, cx.Field]
Forcings = shared_values_lib.Forcings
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

  @abc.abstractmethod
  def check_shared_keys(self, available: Collection[str]) -> None:
    """Raises if a learned component reads named values not available to it.

    Args:
      available: Names of the named values of the model and of every forcing
        read as a named value.
    """

  @abc.abstractmethod
  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      named: State,
      rng: cx.Field,
  ) -> State:
    """Returns nondimensional prognostics, including `time`.

    Args:
      inputs: Input datasets.
      forcings: Dynamic inputs, of which learned components read named
        values at the time of the state.
      named: Named values of the model, such as random samples.
      rng: Key for random processes of learned components.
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
  def inputs_spec(self) -> InputsSpec:
    spec = {
        k: data_specs.CoordSpec.with_any_timedelta(c, optional_timedelta=True)
        for k, c in self.template.items()
    }
    return {k: spec | {'time': _time_spec()} for k in self.selected_by}

  def check_shared_keys(self, available: Collection[str]) -> None:
    del available  # No learned components.

  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      named: State,
      rng: cx.Field,
  ) -> State:
    del forcings, named, rng  # Unused.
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
    physics_step_lib.check_coordinates(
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
      correction: nnx.Module | None,
      correction_randomness: Mapping[
          str, shared_values_lib.SharedRandomProcess
      ],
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
      correction: Maps nondimensional inputs on `levels`, plus `time`, to
        nodal corrections keyed by model state variables, except that wind
        corrections are given as `u_component_of_wind` and
        `v_component_of_wind` and converted to divergence and vorticity. It
        holds no state, and reads named values from its inputs.
      correction_randomness: Random processes of the correction, by the name
        of the sample it reads; empty without a correction.
      correction_timedelta: Timedeltas of the inputs passed to `correction`,
        which must include 0 and must all be present in the data. If None,
        `correction` receives inputs at zero timedelta without a `timedelta`
        axis.
    """
    if correction is None:
      if correction_timedelta is not None:
        raise ValueError('correction_timedelta requires a correction.')
      if correction_randomness:
        raise ValueError('correction_randomness requires a correction.')
    else:
      shared_values_lib.check_holds_no_state(
          correction, 'Assimilation correction'
      )
    if correction_timedelta is not None:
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
    self.correction_randomness = nnx.data(dict(correction_randomness))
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

  def check_shared_keys(self, available: Collection[str]) -> None:
    if self.correction is None:
      return
    component = f'Assimilation correction of {self.data_key!r}'
    shared_values_lib.check_disjoint_names(
        available, self.correction_randomness, component
    )
    shared_values_lib.check_shared_keys(
        self.correction,
        set(available) | set(self.correction_randomness),
        component,
    )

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
      named: State,
      rng: cx.Field,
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
          state, correction_inputs | {'time': time}, forcings, named, rng
      )
    state = self._mesh.with_sharding_constraint(self.clip(state), 'vertical')
    return state | {'time': time}

  def _correct(
      self,
      state: State,
      correction_inputs: State,
      forcings: Forcings,
      named: State,
      rng: cx.Field,
  ) -> State:
    """Returns `state` plus the correction computed from `correction_inputs`."""
    assert self.correction is not None
    random_states = shared_values_lib.initial_random_states(
        self.correction_randomness, rng
    )
    samples = {
        name: self.correction_randomness[name].value(random_state)
        for name, random_state in random_states.items()
    }
    values = (
        named
        | samples
        | shared_values_lib.forcing_values(
            [self.correction], forcings, correction_inputs['time']
        )
    )
    correction = self.correction(
        shared_values_lib.with_named_values(
            self.correction, correction_inputs, values
        )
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
    physics_step_lib.check_coordinates(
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
  def inputs_spec(self) -> InputsSpec:
    return operator_utils.merge_inputs_specs(
        *(init.inputs_spec for init in self.initializers)
    )

  def check_shared_keys(self, available: Collection[str]) -> None:
    for initializer in self.initializers:
      initializer.check_shared_keys(available)

  def __call__(
      self,
      inputs: dict[str, State],
      forcings: Forcings,
      named: State,
      rng: cx.Field,
  ) -> State:
    for initializer in self.initializers:
      if any(k in inputs for k in initializer.selected_by):
        return initializer(inputs, forcings, named, rng)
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
    randomness: Random processes of `module`, by the name of the sample.
    timedelta: Timedeltas of the inputs passed to `module`, if any.
  """

  module: nnx.Module
  randomness: Mapping[str, shared_values_lib.SharedRandomProcess]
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

  def build_correction(
      self,
      features: dict[str, features_lib.Feature],
      parts: features_lib.FeatureParts,
  ) -> AssimilationCorrection | None:
    """Builds the configured correction, if any."""
    if self.correction is None:
      return None
    randomness = self.correction.build_randomness(parts)
    return AssimilationCorrection(
        self.correction.build(features, parts, self.levels(), randomness),
        randomness,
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
        correction_randomness=(
            {} if correction is None else correction.randomness
        ),
        correction_timedelta=(
            None if correction is None else correction.timedelta
        ),
    )
