"""Units of a model's inputs and outputs."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses

import coordax as cx
from neuralgcm.base import defaults
from neuralgcm.base import units_utils
from terrax.core import transforms
from terrax.core import typing
from terrax.core import units

State = dict[str, cx.Field]

# Prefix of dataset and query keys in simulation units.
NONDIM_PREFIX = 'nondim_'


# eq=False keeps identity hashing: nnx hashes static attributes, and hashing by
# value would fail on the `units_mapping` dict.
@dataclasses.dataclass(frozen=True, eq=False)
class ModelUnits:
  """Simulation units and the physical units of variables at the boundary.

  Datasets and queries with keys prefixed by `'nondim_'` are in simulation
  units; all others are in the physical units given by `units_mapping`.
  """

  sim_units: units.SimUnits
  units_mapping: Mapping[str, str]

  @classmethod
  def create(
      cls, sim_units: units.SimUnits, tracer_names: tuple[str, ...]
  ) -> ModelUnits:
    """Returns default physical units, with dimensionless tracers."""
    mapping = (
        dict(defaults.DEFAULT_UNITS_MAPPING)
        | {k: 'dimensionless' for k in tracer_names}
        | {f'{k}_ylm': 'dimensionless' for k in tracer_names}
    )
    return cls(sim_units, mapping)

  def nondimensionalize(self, fields: State) -> State:
    return transforms.Nondimensionalize(
        self.sim_units, inputs_to_units_mapping=dict(self.units_mapping)
    )(fields)

  def nondim_query(self, query: typing.Query) -> typing.Query:
    return units_utils.nondim_query(query, self.sim_units, self.units_mapping)

  def redimensionalize(self, fields: State) -> State:
    return units_utils.units_passage(
        fields, self.sim_units, None, self.units_mapping
    )
