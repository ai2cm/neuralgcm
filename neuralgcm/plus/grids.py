"""Horizontal and vertical grids of a hybrid model, consistent by design."""

from __future__ import annotations

import dataclasses
from typing import Literal

from terrax.core import coordinates
from terrax.core import interpolators
from terrax.core import parallelism
from terrax.core import scales
from terrax.core import spherical_harmonics


# How spherical harmonic transforms compute their Fourier transforms. Dinosaur
# defaults to FFTs on GPUs when no spatial dimension is sharded, but XLA cannot
# partition an FFT over devices: with batches or ensembles sharded, it gathers
# the whole array onto every device for each transform. Matrix products
# partition. Dinosaur measured FFTs to be the faster of the two on one GPU at
# T170; the two have not been compared at the demo's resolution.
FOURIER_METHOD: spherical_harmonics.FourierMethods = 'matmul'


def _make_ylm_map(
    lon_lat_grid: coordinates.LonLatGrid,
    ylm_grid: coordinates.SphericalHarmonicGrid,
    mesh: parallelism.Mesh,
    radius: float,
) -> spherical_harmonics.FixedYlmMapping:
  return spherical_harmonics.FixedYlmMapping(
      lon_lat_grid=lon_lat_grid,
      ylm_grid=ylm_grid,
      mesh=mesh,
      radius=radius,
      basis_as_jax_arrays=True,
      fourier_method=FOURIER_METHOD,
  )


def _validate_resolves(ylm_map: spherical_harmonics.FixedYlmMapping, name: str):
  """Raises if the nodal grid cannot represent the spectral truncation."""
  max_wavenumber = ylm_map.ylm_grid.longitude_wavenumbers - 1
  grid = ylm_map.lon_lat_grid
  if grid.longitude_nodes < 2 * max_wavenumber + 1 or (
      grid.latitude_nodes < max_wavenumber + 1
  ):
    raise ValueError(
        f'{name} nodal grid ({grid.longitude_nodes}x{grid.latitude_nodes}) is'
        f' too coarse for spectral truncation at wavenumber {max_wavenumber}.'
    )


@dataclasses.dataclass(frozen=True)
class ModelGrids:
  """Grids on which a hybrid model operates.

  The learned physics, observation operators and prognostic state live on
  `model`. The dynamical core integrates on `dycore`, which may be a different
  (typically unaliased, i.e. finer nodal) grid. `create` makes `dycore is
  model` when the grids are equal. Both share `levels`, mesh, radius and
  spherical harmonics method, which construction checks.

  Attributes:
    model: Spherical harmonic mapping of the model grid.
    dycore: Spherical harmonic mapping of the dynamical core grid.
    levels: Vertical levels shared by the model and the dynamical core.
  """

  model: spherical_harmonics.FixedYlmMapping
  dycore: spherical_harmonics.FixedYlmMapping
  levels: coordinates.SigmaLevels

  def __post_init__(self):
    if self.dycore.radius != self.model.radius:
      raise ValueError(
          f'Dycore radius {self.dycore.radius} differs from model radius'
          f' {self.model.radius}.'
      )
    if self.dycore.mesh != self.model.mesh:
      raise ValueError('Dycore and model grids must share a mesh.')
    model_method = self.model.ylm_grid.spherical_harmonics_method
    dycore_method = self.dycore.ylm_grid.spherical_harmonics_method
    if model_method != dycore_method:
      raise ValueError(
          f'Dycore spherical harmonics method {dycore_method!r} differs from'
          f' model method {model_method!r}.'
      )
    _validate_resolves(self.model, 'Model')
    _validate_resolves(self.dycore, 'Dycore')

  @classmethod
  def create(
      cls,
      *,
      lon_lat_grid: coordinates.LonLatGrid,
      ylm_grid: coordinates.SphericalHarmonicGrid,
      levels: coordinates.SigmaLevels,
      mesh: parallelism.Mesh,
      radius: float,
      dycore_lon_lat_grid: coordinates.LonLatGrid | None = None,
      dycore_ylm_grid: coordinates.SphericalHarmonicGrid | None = None,
  ) -> ModelGrids:
    """Creates grids sharing `mesh` and `radius`.

    Args:
      lon_lat_grid: Nodal model grid.
      ylm_grid: Spectral model grid.
      levels: Vertical levels.
      mesh: Parallelism mesh used for all spherical harmonic transforms.
      radius: Planet radius used for all spherical harmonic transforms.
      dycore_lon_lat_grid: Nodal dycore grid, or None to use the model grid.
      dycore_ylm_grid: Spectral dycore grid, or None to use the model grid.
        Must be given if and only if `dycore_lon_lat_grid` is given.

    Returns:
      The grids.
    """
    if (dycore_lon_lat_grid is None) != (dycore_ylm_grid is None):
      raise ValueError(
          'dycore_lon_lat_grid and dycore_ylm_grid must be given together.'
      )
    model = _make_ylm_map(lon_lat_grid, ylm_grid, mesh, radius)
    if dycore_lon_lat_grid is None or dycore_ylm_grid is None:
      dycore = model
    else:
      dycore = _make_ylm_map(dycore_lon_lat_grid, dycore_ylm_grid, mesh, radius)
      if dycore == model:
        dycore = model
    return cls(model=model, dycore=dycore, levels=levels)

  @property
  def has_separate_dycore_grid(self) -> bool:
    return self.dycore != self.model

  def to_dycore_regridder(self) -> interpolators.SpectralRegridder | None:
    """Model-to-dycore spectral regridder, or None if grids are shared."""
    if not self.has_separate_dycore_grid:
      return None
    return interpolators.SpectralRegridder(self.dycore.ylm_grid)

  def to_model_regridder(self) -> interpolators.SpectralRegridder | None:
    """Dycore-to-model spectral regridder, or None if grids are shared."""
    if not self.has_separate_dycore_grid:
      return None
    return interpolators.SpectralRegridder(self.model.ylm_grid)


@dataclasses.dataclass
class SigmaLevelsConfig:
  """Equidistant sigma levels.

  Parameters:
    n_levels: Number of vertical layers.
  """

  n_levels: int

  def build(self) -> coordinates.SigmaLevels:
    return coordinates.SigmaLevels.equidistant(self.n_levels)


@dataclasses.dataclass
class ModelGridConfig:
  """The model grid: a linear Gaussian ("TL") grid.

  Parameters:
    truncation: Maximum resolved wavenumber, e.g. 63 for TL63. The nodal grid
      follows from it: 2(T+1) longitudes by T+1 Gaussian latitudes (128x64 for
      TL63), which requires an odd truncation.
  """

  truncation: int

  def __post_init__(self):
    if (self.truncation + 1) % 2 != 0:
      raise ValueError(
          'Linear Gaussian grids require an odd truncation (e.g. 63), got'
          f' {self.truncation}.'
      )

  def build_lon_lat_grid(self) -> coordinates.LonLatGrid:
    return coordinates.LonLatGrid.construct(
        gaussian_nodes=(self.truncation + 1) // 2
    )

  def build_ylm_grid(self) -> coordinates.SphericalHarmonicGrid:
    return coordinates.SphericalHarmonicGrid.construct(
        max_wavenumber=self.truncation
    )


Dealiasing = Literal['linear', 'quadratic', 'cubic']
# Order of the products a nodal grid resolves without aliasing, as in
# dinosaur's `spherical_harmonic.Grid.with_wavenumbers`.
_DEALIASING_ORDERS: dict[str, int] = {'linear': 2, 'quadratic': 3, 'cubic': 4}


@dataclasses.dataclass
class DycoreGridConfig:
  """A Gaussian grid for the dynamical core, distinct from the model grid.

  Parameters:
    truncation: Maximum resolved wavenumber, as in `ModelGridConfig.truncation`.
    dealiasing: Highest order of products of fields the nodal grid resolves
      without aliasing. The grid has p(T+1)+1 longitudes for order p (2, 3 and
      4 for linear, quadratic and cubic), and half as many Gaussian latitudes,
      rounded up. This is dinosaur's `Grid.with_wavenumbers` rule for the T+1
      wavenumbers 0..T, which is p nodes more than truncation T strictly needs.
      For example, quadratic at truncation 62 gives the demo's 190x95 grid.
  """

  truncation: int
  dealiasing: Dealiasing = 'quadratic'

  def __post_init__(self):
    if self.truncation < 0:
      raise ValueError(
          f'Dycore truncation must be non-negative, got {self.truncation}.'
      )
    if self.dealiasing not in _DEALIASING_ORDERS:
      raise ValueError(
          f'Dealiasing must be one of {sorted(_DEALIASING_ORDERS)}, got'
          f' {self.dealiasing!r}.'
      )

  @property
  def longitude_nodes(self) -> int:
    order = _DEALIASING_ORDERS[self.dealiasing]
    return order * (self.truncation + 1) + 1

  @property
  def latitude_nodes(self) -> int:
    return -(-self.longitude_nodes // 2)

  def build_lon_lat_grid(self) -> coordinates.LonLatGrid:
    return coordinates.LonLatGrid.construct(
        longitude_nodes=self.longitude_nodes,
        latitude_nodes=self.latitude_nodes,
        latitude_spacing='gauss',
        longitude_offset=0.0,
    )

  def build_ylm_grid(self) -> coordinates.SphericalHarmonicGrid:
    return coordinates.SphericalHarmonicGrid.with_wavenumbers(
        longitude_wavenumbers=self.truncation + 1
    )


@dataclasses.dataclass
class GridsConfig:
  """Configuration of model and dynamical core grids.

  Parameters:
    model: The model grid.
    levels: Vertical levels.
    dycore: Separate dynamical core grid, or None to integrate the dynamics
      on the model grid.
  """

  model: ModelGridConfig
  levels: SigmaLevelsConfig
  dycore: DycoreGridConfig | None = None

  def build(self, mesh: parallelism.Mesh) -> ModelGrids:
    if self.dycore is None:
      dycore_lon_lat_grid = None
      dycore_ylm_grid = None
    else:
      dycore_lon_lat_grid = self.dycore.build_lon_lat_grid()
      dycore_ylm_grid = self.dycore.build_ylm_grid()
    return ModelGrids.create(
        lon_lat_grid=self.model.build_lon_lat_grid(),
        ylm_grid=self.model.build_ylm_grid(),
        levels=self.levels.build(),
        mesh=mesh,
        radius=scales.RADIUS.m,
        dycore_lon_lat_grid=dycore_lon_lat_grid,
        dycore_ylm_grid=dycore_ylm_grid,
    )
