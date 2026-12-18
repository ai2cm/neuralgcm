"""A taper of the learned physics' tendencies over the model's top sigma levels.

`TaperTopLevels` multiplies every field on the model's sigma levels by a
per-level factor, counting from the top level; levels past the factors given
keep factor 1. Fields without the sigma axis (log surface pressure) pass
through unchanged. `demo_config`'s `level_taper` makes it the learned physics'
`tendency_taper` (`neuralgcm.base.parameterizations.ModalParameterization`),
which applies it to the nodal tendencies of u, v, temperature and specific
humidity in physical units, before u and v become divergence and vorticity and
the tendencies are filtered. Both of those steps act on each level alone, so
divergence and vorticity tendencies are tapered by the same factors.

The factors are static: the transform holds no variable, so a checkpoint saved
without it restores into a model with it (and back), and only the model's
config records the taper.
"""

import coordax as cx
from flax import nnx
import numpy as np
from terrax.core import coordinates
from terrax.core import transforms


@nnx.dataclass
class TaperTopLevels(transforms.PytreeTransformABC):
  """Scales fields on `levels` by `factors`, from the top level down.

  Attributes:
    levels: the sigma levels the tapered fields are on, top level first.
    factors: the factor of each level from the top: `factors[0]` for the top
      level, `factors[1]` for the next. Levels below them keep factor 1.
  """

  levels: coordinates.SigmaLevels = nnx.static()
  factors: tuple[float, ...] = nnx.static()

  def __post_init__(self):
    self.factors = tuple(float(f) for f in self.factors)
    n_levels = self.levels.shape[0]
    if not self.factors:
      raise ValueError('factors must name at least one level')
    if len(self.factors) > n_levels:
      raise ValueError(
          f'{len(self.factors)} factors for {n_levels} levels: {self.factors}'
      )
    if not all(np.isfinite(f) and f >= 0 for f in self.factors):
      raise ValueError(f'factors must be finite and >= 0, got {self.factors}')
    centers = self.levels.sigma_levels.centers
    if not np.all(np.diff(centers) > 0):
      raise ValueError(f'levels must run from the top down, got {centers}')

  def multipliers(self) -> np.ndarray:
    """The factor of every level, top first."""
    full = np.ones(self.levels.shape, np.float32)
    full[: len(self.factors)] = self.factors
    return full

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    taper = cx.field(self.multipliers(), self.levels)
    return {
        k: v * taper if self.levels.dims[0] in v.dims else v
        for k, v in inputs.items()
    }
