"""Model time stepping intervals, guaranteed to be mutually consistent."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from terrax.core import units


def _exact_ratio(
    numerator: np.timedelta64, denominator: np.timedelta64, message: str
) -> int:
  ratio, remainder = divmod(numerator, denominator)
  if remainder != np.timedelta64(0, 's') or ratio < 1:
    raise ValueError(message)
  return int(ratio)


def parse_duration(value: str) -> np.timedelta64:
  """Parses a duration string such as '1h' or '40 minutes', to nanoseconds.

  All durations in configs are parsed by `pandas.Timedelta`, so they share one
  syntax.
  """
  return pd.Timedelta(value).to_timedelta64()


def parse_timedelta(value: str) -> np.timedelta64:
  """Parses a duration string such as '1h' or '20min' to whole seconds.

  Raises if the duration is not a whole number of seconds, rather than
  silently truncating it.
  """
  duration = parse_duration(value)
  seconds, remainder = divmod(duration, np.timedelta64(1, 's'))
  if remainder != np.timedelta64(0, 's'):
    raise ValueError(f'Duration {value!r} is not a whole number of seconds.')
  return np.timedelta64(int(seconds), 's')


@dataclasses.dataclass(frozen=True)
class ModelTimesteps:
  """Nested time stepping intervals of a hybrid model.

  One `timestep` consists of `num_aggregation_steps` intervals of
  `aggregate_every`, each consisting of `num_physics_steps` intervals of
  `physics_timestep`, each consisting of `dycore_substeps` dynamical core steps
  of `dycore_timestep`. Construction raises unless every interval divides the
  enclosing one exactly.

  Attributes:
    timestep: Interval advanced by one model step (`Model.advance`).
    aggregate_every: Interval of the model's aggregation loop, at which
      aggregation diagnostics will be collected once they are supported.
    physics_timestep: Interval between learned physics evaluations, over which
      tendencies are held fixed.
    dycore_substeps: Number of dynamical core steps per physics timestep.
  """

  timestep: np.timedelta64
  aggregate_every: np.timedelta64
  physics_timestep: np.timedelta64
  dycore_substeps: int

  def __post_init__(self):
    for name in ('timestep', 'aggregate_every', 'physics_timestep'):
      value = getattr(self, name)
      if value <= np.timedelta64(0, 's'):
        raise ValueError(f'{name} must be positive, got {value}.')
    # Validates divisibility eagerly so inconsistent timesteps cannot exist.
    _ = self.num_aggregation_steps
    _ = self.num_physics_steps
    _ = self.dycore_timestep

  @property
  def num_aggregation_steps(self) -> int:
    """Number of `aggregate_every` intervals per `timestep`."""
    return _exact_ratio(
        self.timestep,
        self.aggregate_every,
        f'aggregate_every ({self.aggregate_every}) must divide timestep'
        f' ({self.timestep}).',
    )

  @property
  def num_physics_steps(self) -> int:
    """Number of `physics_timestep` intervals per `aggregate_every`."""
    return _exact_ratio(
        self.aggregate_every,
        self.physics_timestep,
        f'physics_timestep ({self.physics_timestep}) must divide'
        f' aggregate_every ({self.aggregate_every}).',
    )

  @property
  def dycore_timestep(self) -> np.timedelta64:
    """Duration of one dynamical core step."""
    if self.dycore_substeps < 1:
      raise ValueError(
          f'dycore_substeps must be positive, got {self.dycore_substeps}.'
      )
    seconds = int(self.physics_timestep / np.timedelta64(1, 's'))
    step, remainder = divmod(seconds, self.dycore_substeps)
    if remainder:
      raise ValueError(
          f'dycore_substeps ({self.dycore_substeps}) must divide'
          f' physics_timestep ({self.physics_timestep}) into whole seconds.'
      )
    return np.timedelta64(step, 's')

  def nondim_dycore_timestep(self, sim_units: units.SimUnits) -> float:
    """Nondimensional dynamical core step, as used by the integrator."""
    # Computed as (nondim physics step) / substeps to match the reference
    # implementation in `LearnedParameterizationSpectralDycore` bit for bit.
    physics_dt = sim_units.nondimensionalize_timedelta64(self.physics_timestep)
    return physics_dt / self.dycore_substeps


@dataclasses.dataclass
class TimestepsConfig:
  """Configuration of model timesteps.

  Durations are strings parsed by `pandas.Timedelta`, e.g. '1h' or '20min',
  and must be whole numbers of seconds.

  Unlike `LearnedParameterizationSpectralDycore`, `dycore_substeps` must divide
  `physics_timestep` into whole seconds (so a '1h' physics timestep cannot have
  7 substeps). The dynamical core step is an exact duration so that the
  spectral filters are built from it exactly as configs written by hand build
  them, e.g. from `np.timedelta64(1200, 's')`; deriving it as a fraction of
  the physics timestep instead can change the filter in its last bit.

  Parameters:
    timestep: Interval advanced by one model step (`Model.advance`).
    aggregate_every: Interval of the model's aggregation loop, at which
      aggregation diagnostics will be collected once they are supported.
      Defaults to `timestep`.
    physics_timestep: Interval between learned physics evaluations. Defaults
      to `aggregate_every`.
    dycore_substeps: Number of dynamical core steps per physics timestep.
  """

  timestep: str
  aggregate_every: str | None = None
  physics_timestep: str | None = None
  dycore_substeps: int = 1

  def __post_init__(self):
    # Building is cheap and validates every interval.
    self.build()

  def build(self) -> ModelTimesteps:
    timestep = parse_timedelta(self.timestep)
    if self.aggregate_every is None:
      aggregate_every = timestep
    else:
      aggregate_every = parse_timedelta(self.aggregate_every)
    if self.physics_timestep is None:
      physics_timestep = aggregate_every
    else:
      physics_timestep = parse_timedelta(self.physics_timestep)
    return ModelTimesteps(
        timestep=timestep,
        aggregate_every=aggregate_every,
        physics_timestep=physics_timestep,
        dycore_substeps=self.dycore_substeps,
    )
