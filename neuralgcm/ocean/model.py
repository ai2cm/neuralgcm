"""An ocean's physics as a NeuralGCM model, stepped by an `OceanStepper`.

`PhysicsOceanModel` holds the stepper's state and steps it one `interval` per
advance, whichever stepper it holds; a stepper is the one part specific to an
ocean. "Physics" sets it apart from oceans learned outright, which NeuralGCM's
other models (such as `neuralgcm.ml.learned_update.LearnedUpdateModel`) cover.
Each advance covers `timestep_hours`: it reads the surface forcing at the
advance's start and holds it over the advance's steps. The forcing is a terrax
transform given the time under "time", such as `forcing_from_dynamic_inputs`.

The interface is in SI units, with temperatures in kelvin. `assimilate` starts
the ocean cold from the inputs under `data_key`, as the stepper takes them
(`OceanStepper.input_coordinates`). Each input may carry a `timedelta` axis, as
terrax's trainer hands the start of a sample; the ocean starts from its zero
lead, as NeuralGCM's models do. Inputs the stepper does not take are ignored;
absent ones it can do without take the stepper's defaults, with a warning.

Every prognostic is a labelled field, as terrax's trainer needs to batch the
model: the stepper's state, which carries its own history, and the time. The
prognostic values are the stepper's prognostic values of its state, and the
time.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.base import defaults
from neuralgcm.base import model
from neuralgcm.base import time_utils
from neuralgcm.ocean import stepper as stepper_lib
import numpy as np
from terrax.core import data_specs
from terrax.core import dynamic_io
from terrax.core import feature_transforms
from terrax.core import observation_operators
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units

_SPEED = 'meter / second'
# The units of the ocean's interface, beside NeuralGCM's defaults.
UNITS = {
    'temperature': 'kelvin',
    # practical salinity (psu) is a ratio; 'gram / kilogram' would be scaled by
    # 1e-3 on its way into SI units
    'salinity': 'dimensionless',
    'u_velocity': _SPEED,
    'v_velocity': _SPEED,
    'sea_surface_temperature': 'kelvin',
    'sea_surface_salinity': 'dimensionless',
    'sea_surface_height': 'meter',
}


def forcing_from_dynamic_inputs(
    stepper: stepper_lib.OceanStepper, observation_key: str
) -> feature_transforms.DynamicInputFeatures:
  """The stepper's surface forcing, served from the dynamic inputs.

  Given the time under "time", it serves each field of the stepper's
  `forcing_coordinates` from `observation_key` of the dynamic inputs. Each
  record serves from its time until the next record's; before the first and
  after the last, the nearest record serves, as for every NeuralGCM dynamic
  input.

  Args:
    stepper: the stepper the forcing is for.
    observation_key: the key of the forcing in the dynamic inputs.

  Returns:
    The forcing, a transform.
  """
  coordinates = dict(stepper.forcing_coordinates)
  return feature_transforms.DynamicInputFeatures(
      tuple(coordinates),
      dynamic_io.DynamicInputSlice(coordinates, observation_key),
  )


@nnx.dataclass(kw_only=True)
class PhysicsOceanModel(model.Model):
  """An ocean, stepped by a stepper under a surface forcing (module docstring).

  Attributes:
    stepper: the ocean's physics.
    forcing: a transform that, given the time under "time", serves the
      stepper's `forcing_coordinates` fields.
    timestep_hours: the length of one advance, a whole number of steps.
    data_key: the key of the ocean's inputs in `assimilate`, and of the
      operator serving its prognostic values as they are when `operators` is
      empty.
  """

  stepper: stepper_lib.OceanStepper
  forcing: transforms.Transform
  timestep_hours: int = nnx.static(default=1)
  data_key: str = nnx.static(default='ocean')
  state: typing.Prognostic = nnx.data(init=False)
  time: typing.Prognostic = nnx.data(init=False)

  def __post_init__(self):
    if self.units_mapping is None:
      self.units_mapping = defaults.DEFAULT_UNITS_MAPPING | UNITS
    if not self.operators:
      self.operators = {
          self.data_key: observation_operators.TransformObservationOperator(
              transforms.Identity()
          )
      }
    super().__post_init__()
    assert self.sim_units is not None  # set by Model.__post_init__
    if self.sim_units.scale != units.SI_UNITS.scale:
      raise ValueError(
          'PhysicsOceanModel runs in SI units: its stepper steps physical'
          ' values'
      )
    if self.timestep_hours < 1:
      raise ValueError(
          f'an advance must cover at least one hour, not {self.timestep_hours}'
      )
    if (self.timestep_hours * 3600) % self.stepper.dt:
      raise ValueError(
          f'{self.timestep_hours} h is not a whole number of'
          f' {self.stepper.dt} s steps'
      )
    # placeholders of the state's structure, replaced by assimilate; an ocean
    # advanced without it runs from NaN, so the omission shows
    unset = {
        name: cx.field(
            jnp.full(coordinate.shape, jnp.nan, jnp.float32), coordinate
        )
        for name, coordinate in self.stepper.input_coordinates.items()
        if name in self.stepper.required_inputs
    }
    placeholder = self.stepper.cold_start(unset)
    observed = jax.eval_shape(self.stepper.prognostic_values, placeholder)
    named = set(self.stepper.input_coordinates) | set(observed)
    if lacking := sorted(named - set(self.units_mapping)):
      raise ValueError(f'units_mapping gives no units of {lacking}')
    self.state = typing.Prognostic(placeholder)
    # coordax's annotation of cx.field leaves out the jax_datetime values it
    # takes, as neuralgcm.classical.primitive_equations notes too
    epoch = cx.field(jdt.to_datetime('1970-01-01T00'))  # pyrefly: ignore[bad-argument-type]
    self.time = typing.Prognostic(epoch)

  @property
  def timestep(self) -> np.timedelta64:
    return np.timedelta64(self.timestep_hours, 'h')

  @property
  def steps_per_advance(self) -> int:
    return int(self.timestep_hours * 3600 // self.stepper.dt)

  @property
  def inputs_spec(
      self,
  ) -> dict[str, dict[str, cx.Coordinate | data_specs.CoordLikeSpec]]:
    taken = dict(self.stepper.input_coordinates) | {'time': cx.Scalar()}
    required = self.stepper.required_inputs | {'time'}
    specs: dict[str, cx.Coordinate | data_specs.CoordLikeSpec] = {}
    for name, coordinate in taken.items():
      spec = data_specs.CoordSpec.with_any_timedelta(
          coordinate, optional_timedelta=True
      )
      specs[name] = spec if name in required else data_specs.OptionalSpec(spec)
    return {self.data_key: specs}

  def assimilate(self, inputs: typing.Observation) -> None:
    """A cold start from `inputs[data_key]` (module docstring)."""
    if self.data_key not in inputs:
      raise ValueError(
          f'no ocean inputs under {self.data_key!r}, only {sorted(inputs)}'
      )
    expected = dict(self.stepper.input_coordinates) | {'time': cx.Scalar()}
    given = {
        name: time_utils.select_zero_timedelta(field)
        for name, field in inputs[self.data_key].items()
        if name in expected
    }
    if missing := sorted(
        (self.stepper.required_inputs | {'time'}) - set(given)
    ):
      raise ValueError(f'the ocean inputs lack {missing}')
    if defaulted := sorted(set(expected) - set(given)):
      # a misspelt input is ignored and its default taken, so name both
      logging.warning(
          'the ocean inputs lack %s, which the stepper defaults; inputs it'
          ' does not take: %s',
          defaulted,
          sorted(set(inputs[self.data_key]) - set(expected)),
      )
    for name, field in given.items():
      if cx.get_coordinate(field) != expected[name]:
        raise ValueError(
            f'the ocean input {name} is on {cx.get_coordinate(field)}, not'
            f' {expected[name]}'
        )
    time = given.pop('time')
    self.state.set_value(self.stepper.cold_start(given))
    self.time.set_value(time)

  def forcing_at_time(self) -> dict[str, cx.Field]:
    """The surface forcing at the time, which an advance holds over its steps.

    Raises:
      ValueError: the forcing lacks a field the stepper takes, or serves one
        on another coordinate.
    """
    served = self.forcing({'time': self.time.get_value()})
    forcing = {}
    for name, coordinate in self.stepper.forcing_coordinates.items():
      if name not in served:
        raise ValueError(f'the forcing serves no {name}')
      if cx.get_coordinate(served[name]) != coordinate:
        raise ValueError(
            f'the forcing serves {name} on {cx.get_coordinate(served[name])},'
            f' not {coordinate}'
        )
      forcing[name] = served[name]
    return forcing

  def advance(self) -> None:
    state = self.stepper.interval(
        self.state.get_value(),
        self.forcing_at_time(),
        steps=self.steps_per_advance,
    )
    self.state.set_value(state)
    self.time.set_value(self.time.get_value() + self.timestep)

  def prognostic_values(self) -> dict[str, cx.Field]:
    return self.stepper.prognostic_values(self.state.get_value()) | {
        'time': self.time.get_value()
    }
