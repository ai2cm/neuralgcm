"""One physics step: learned tendencies integrated by the dynamical core."""

from __future__ import annotations

from collections.abc import Mapping
from typing import final

import coordax as cx
from flax import nnx
import jax_datetime as jdt
from neuralgcm.plus import dycore as dycore_lib
import numpy as np
from terrax.core import diagnostics
from terrax.core import module_utils

State = dict[str, cx.Field]


def check_coordinates(
    fields: State, expected: Mapping[str, cx.Coordinate], description: str
):
  """Raises if `fields` differ from `expected` coordinates of common keys."""
  for k, v in fields.items():
    if k in expected and v.coordinate != expected[k]:
      raise ValueError(
          f'{description} {k!r} has coordinate {v.coordinate}, '
          f'expected {expected[k]}.'
      )


@final
class PhysicsStep(nnx.Module):
  """Advances prognostics by one physics timestep.

  A step computes tendencies of every prognostic with `learned_physics`,
  updates the tendency diagnostics in order, integrates the tendencies with
  the dynamical core, advances `time` and advances diagnostic clocks.

  The step is stateful, like the terrax modules it calls: tendency diagnostics
  keep their values in simulation variables, which other modules read by
  holding the diagnostic. `Model` runs it on a copy of itself, see
  `simulation_state`.
  """

  def __init__(
      self,
      *,
      learned_physics: nnx.Module,
      dycore: dycore_lib.DynamicalCore,
      timestep: np.timedelta64,
      tendency_diagnostics: Mapping[str, diagnostics.DiagnosticModule],
  ):
    """Initializes the physics step.

    Args:
      learned_physics: Maps prognostics, including `time`, to nondimensional
        tendencies of every prognostic other than `time`.
      dycore: Integrates tendencies over one physics timestep.
      timestep: Duration of one physics step.
      tendency_diagnostics: Diagnostic modules called with the tendencies and
        `prognostics=` the prognostics at the start of the step, in order. A
        module reading values of a diagnostic, by holding it, reads those of
        the same step only when called after the diagnostic.
    """
    names: dict[str, str] = {}
    for name, diagnostic in tendency_diagnostics.items():
      for value_name in diagnostic.diagnostic_values():
        if value_name in names:
          raise ValueError(
              f'Tendency diagnostics {names[value_name]!r} and {name!r} both'
              f' have a value named {value_name!r}.'
          )
        names[value_name] = name
    self.learned_physics = learned_physics
    self.dycore = dycore
    self.timestep = timestep
    self.tendency_diagnostics = nnx.data(dict(tendency_diagnostics))

  def __call__(self, prognostics: State) -> State:
    """Returns prognostics advanced by one physics step.

    Args:
      prognostics: Prognostics at the start of the step.

    Returns:
      Prognostics at the end of the step.
    """
    tendencies = self.learned_physics(prognostics)
    expected_keys = set(prognostics) - {'time'}
    if set(tendencies) != expected_keys:
      raise ValueError(
          'learned physics must return tendencies of every prognostic'
          f' {sorted(expected_keys)}, got {sorted(tendencies)}.'
      )
    check_coordinates(
        tendencies,
        {k: v.coordinate for k, v in prognostics.items()},
        'Tendency of',
    )
    for diagnostic in self.tendency_diagnostics.values():
      diagnostic(tendencies, prognostics=prognostics)

    state = {k: v for k, v in prognostics.items() if k != 'time'}
    state = self.dycore.step(state, tendencies)
    state['time'] = prognostics['time'] + self.timestep

    clock_inputs = {'timedelta': jdt.to_timedelta(self.timestep)}
    for diagnostic in module_utils.retrieve_subclass_modules(
        self.tendency_diagnostics, diagnostics.TemporalDiagnosticModule
    ):
      diagnostic.advance_clock(clock_inputs)
    return state

  def diagnostic_values(self) -> State:
    """Returns nondimensional values of the tendency diagnostics."""
    values = {}
    for diagnostic in self.tendency_diagnostics.values():
      values |= diagnostic.diagnostic_values()
    return values
