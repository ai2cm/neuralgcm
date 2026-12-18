"""What component configs may check of the model config they belong to."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class ModelSummary:
  """Facts of a model config that its component configs check references by.

  A component config that reads another component by name, such as a fixer
  reading an operator, checks with a summary that the component
  exists and provides what it reads, before anything is built.

  Attributes:
    physics_timestep: Duration of one atmosphere step.
    tracers: Names of the tracers in the prognostic state.
    operator_variables: Variables each configured operator predicts on the
      model's horizontal grid, without a vertical axis, by operator key.
      Values of the water budget observed as an operator are not included, so
      components checked with a summary read configured operators only.
  """

  physics_timestep: np.timedelta64
  tracers: tuple[str, ...]
  operator_variables: Mapping[str, frozenset[str]]
