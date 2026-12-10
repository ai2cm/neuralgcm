"""Orography on the model and dynamical core grids, built from data."""

from __future__ import annotations

import dataclasses

from flax import nnx
from neuralgcm.plus import grids as grids_lib
from terrax.core import orographies
from terrax.core import spherical_harmonics
from terrax.core import units
import xarray


@dataclasses.dataclass(frozen=True)
class Orographies:
  """Orography modules on the model and dynamical core grids.

  When the grids are shared, `dycore is model`.

  Attributes:
    model: Orography on the model grid.
    dycore: Orography on the dynamical core grid.
  """

  model: orographies.ModalOrography
  dycore: orographies.ModalOrography


@dataclasses.dataclass
class OrographyConfig:
  """Configuration of spectral orography.

  Orography values are set from data when built, so built modules are never
  placeholders awaiting calibration.

  Parameters:
    correction_scale: Scale of a learned, zero-initialized spectral correction
      added to the data orography, or None for no learned correction.
  """

  correction_scale: float | None = None

  def _build_one(
      self,
      ylm_map: spherical_harmonics.FixedYlmMapping,
      rngs: nnx.Rngs,
  ) -> orographies.ModalOrography:
    if self.correction_scale is None:
      return orographies.ModalOrography(
          ylm_map=ylm_map, mem_layout='2d', rngs=rngs
      )
    return orographies.ModalOrographyWithCorrection(
        ylm_map=ylm_map,
        correction_scale=self.correction_scale,
        correction_initializer=nnx.initializers.zeros_init(),
        mem_layout='2d',
        rngs=rngs,
    )

  def build(
      self,
      grids: grids_lib.ModelGrids,
      surface_data: xarray.Dataset,
      sim_units: units.SimUnits,
      rngs: nnx.Rngs,
  ) -> Orographies:
    """Builds orography from `surface_data`.

    Args:
      grids: Model grids.
      surface_data: Dataset with an `orography` or `geopotential_at_surface`
        variable on the model's nodal grid.
      sim_units: Units used to nondimensionalize orography.
      rngs: Random number generators for parameter initialization.

    Returns:
      Orography modules with values set from `surface_data`.
    """
    model = self._build_one(grids.model, rngs)
    if grids.has_separate_dycore_grid:
      dycore = self._build_one(grids.dycore, rngs)
    else:
      dycore = model
    # Orography is set from data here, inside the build, so returned modules
    # are always complete, and terrax's own conversion from data is reused.
    # Open question: orography is model state saved in checkpoints, yet every
    # build requires `surface_data`, including builds whose values will be
    # replaced by a restored checkpoint. Deciding whether such builds may omit
    # the data is deferred to the stage that adds checkpoint restoring.
    for module in {id(model): model, id(dycore): dycore}.values():
      module.update_from_xarray(
          surface_data, sim_units=sim_units, data_ylm_map=grids.model
      )
    return Orographies(model=model, dycore=dycore)
