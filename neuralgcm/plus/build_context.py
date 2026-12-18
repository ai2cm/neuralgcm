"""What the components of one model are built from."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools

import coordax as cx
from flax import nnx
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import model_units as model_units_lib
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import prognostics as prognostics_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import timesteps as timesteps_lib
import numpy as np
from terrax.atmosphere import transforms as atm_transforms
from terrax.core import coordinates
from terrax.core import feature_transforms
from terrax.core import orographies
from terrax.core import parallelism
from terrax.core import transforms
from terrax.core import units


class BuildContext:
  """What the components of one model are built from.

  Every config's `build` takes the context of its model: build inputs such
  as grids, model data, units and timesteps, the model's random fields, and
  modules that several components share, such as the gradients transform and
  the land/sea mask. A shared module is built when a component first uses
  it, and every component of the model then uses that one module, so
  data-derived constants are held once.
  """

  def __init__(
      self,
      *,
      grids: grids_lib.ModelGrids,
      orography: orography_lib.Orographies,
      data: model_data_lib.ModelData,
      sim_units: units.SimUnits,
      tracers: Sequence[str],
      timesteps: timesteps_lib.ModelTimesteps,
      random_fields: Mapping[str, random_fields_lib.RandomField],
      feature_groups: Mapping[str, Sequence[str]],
      rngs: nnx.Rngs,
  ):
    """Initializes the context.

    Args:
      grids: Model and dynamical core grids.
      orography: Orography on those grids.
      data: Values derived from data, on the model's grids.
      sim_units: Simulation units.
      tracers: Names of tracers in the prognostic state.
      timesteps: Model timesteps.
      random_fields: The model's random fields, by name.
      feature_groups: Names of the features of each of the model's feature
        groups.
      rngs: Random number generators for parameter initialization.
    """
    self.grids = grids
    self.orography = orography
    self.data = data
    self.sim_units = sim_units
    self.tracers = tuple(tracers)
    self.timesteps = timesteps
    self.random_fields = dict(random_fields)
    self.feature_groups = {k: tuple(v) for k, v in feature_groups.items()}
    self.rngs = rngs

  @property
  def grid(self) -> coordinates.LonLatGrid:
    """The model's lon-lat grid."""
    return self.grids.model.lon_lat_grid

  @property
  def mesh(self) -> parallelism.Mesh:
    return self.grids.model.mesh

  @property
  def physics_timestep(self) -> np.timedelta64:
    return self.timesteps.physics_timestep

  @property
  def state_shapes(self) -> dict[str, cx.Field]:
    """Shapes of the prognostics, including `time`."""
    return prognostics_lib.state_shapes(self.grids, self.tracers)

  @functools.cached_property
  def units(self) -> model_units_lib.ModelUnits:
    """Physical units of the model's variables."""
    return model_units_lib.ModelUnits.create(self.sim_units, self.tracers)

  @functools.cached_property
  def gradients(self) -> transforms.ToModalWithDerivatives:
    return transforms.ToModalWithDerivatives(
        ylm_map=self.grids.model, attenuations=(0.0,)
    )

  @functools.cached_property
  def nodal_orography(self) -> orographies.Orography:
    module = orographies.Orography(grid=self.grid, rngs=self.rngs)
    module.update_from_xarray(self.data.surface, sim_units=self.sim_units)
    return module

  @functools.cached_property
  def land_sea_mask(self) -> feature_transforms.ParamFeatures:
    module = feature_transforms.ParamFeatures(
        {model_data_lib.LAND_SEA_MASK_KEY: self.grid}, rngs=self.rngs
    )
    module.update_from_xarray(
        self.data.land_sea_mask(), sim_units=self.sim_units
    )
    return module

  @functools.cached_property
  def prognostics(self) -> transforms.Sequential:
    """Prognostics with winds and horizontal gradients."""
    return transforms.Sequential([
        transforms.SelectKeys(
            prognostics_lib.volume_variables(self.tracers)
            + (prognostics_lib.SURFACE_PRESSURE,)
        ),
        atm_transforms.PrognosticsWithVelocityAndGrads(
            ylm_map=self.grids.model,
            compute_grads_transform=self.gradients,
        ),
    ])
