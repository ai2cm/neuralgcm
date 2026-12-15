"""Values derived from data that a model is built from.

A model's orography, land/sea mask and output scales come from data files.
They are read and checked before the model is built, into a `ModelData`, which
builders take as an argument. Built modules are therefore complete when
returned, and an inference checkpoint stores the `ModelData` alongside the
model configuration, so loading the model needs no data files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Literal

import coordax as cx
import fsspec
import numpy as np
from terrax.core import coordinates
from terrax.core import field_utils
from terrax.core import transforms
from terrax.core import xarray_utils
import xarray

_OROGRAPHY_KEYS = ('orography', 'geopotential_at_surface')
LAND_SEA_MASK_KEY = 'land_sea_mask'


# eq=False: the generated __eq__ would compare datasets with `==`, which is
# elementwise, and `bool` of the result is true whenever it has variables.
@dataclasses.dataclass(frozen=True, eq=False)
class ModelData:
  """Values derived from data that a model is built from.

  Attributes:
    surface: Surface fields on the model's nodal grid: `orography`, or
      `geopotential_at_surface` if there is no `orography`, and optionally
      `land_sea_mask`. Each variable has a `units` attribute.
    scales: Scale tables keyed by name; see `standardize_from_normalized`.
  """

  surface: xarray.Dataset
  scales: Mapping[str, xarray.Dataset] = dataclasses.field(default_factory=dict)

  def __post_init__(self):
    if not any(k in self.surface.data_vars for k in _OROGRAPHY_KEYS):
      raise ValueError(
          f'Surface data needs one of {list(_OROGRAPHY_KEYS)}, found'
          f' {sorted(map(str, self.surface.data_vars))}.'
      )
    for name, table in self.scales.items():
      for key, values in table.data_vars.items():
        if values.ndim > 1:
          raise ValueError(
              f'Scale table {name!r} variable {key!r} has dimensions'
              f' {values.dims}; scales are scalars or vertical profiles.'
          )

  @classmethod
  def from_datasets(
      cls,
      surface: xarray.Dataset,
      scales: Mapping[str, xarray.Dataset] | None = None,
  ) -> ModelData:
    """Selects the variables a model uses from `surface` and loads them.

    Surface variables are transposed to `(longitude, latitude)`, the order of
    the model's grid, so data in `(latitude, longitude)` order is accepted.
    """
    keys = [k for k in _OROGRAPHY_KEYS if k in surface.data_vars][:1]
    if LAND_SEA_MASK_KEY in surface.data_vars:
      keys.append(LAND_SEA_MASK_KEY)
    return cls(
        surface=surface[keys].transpose('longitude', 'latitude').load(),
        scales={k: v.load() for k, v in (scales or {}).items()},
    )

  def check_grid(self, grid: coordinates.LonLatGrid):
    """Raises if surface fields are not on `grid`."""
    for key, values in self.surface.data_vars.items():
      coordinate = xarray_utils.from_xarray(values).coordinate
      if coordinate != grid:
        raise ValueError(
            f'Surface data {key!r} is on {coordinate}, which does not match'
            f' the model grid {grid}.'
        )

  def land_sea_mask(self) -> xarray.Dataset:
    """Dataset holding only the land/sea mask, for `update_from_xarray`."""
    if LAND_SEA_MASK_KEY not in self.surface.data_vars:
      raise ValueError(
          f'Surface data has no {LAND_SEA_MASK_KEY!r}, which the model reads.'
      )
    return self.surface[[LAND_SEA_MASK_KEY]]

  def scale_table(self, name: str) -> xarray.Dataset:
    """Returns the scale table `name`, raising if there is none."""
    if name not in self.scales:
      raise ValueError(
          f'Scale table {name!r} is not in the model data, available:'
          f' {sorted(self.scales)}.'
      )
    return self.scales[name]


@dataclasses.dataclass
class ModelDataConfig:
  """Paths of the data a model is built from.

  Paths are local paths or URLs fsspec opens, such as `gs://` paths.

  Parameters:
    surface_path: Path of a netCDF dataset with surface fields on the model's
      nodal grid; see `ModelData.surface`.
    scales: Paths of netCDF scale tables, keyed by the names model
      configurations refer to them by.
  """

  surface_path: str
  scales: dict[str, str] = dataclasses.field(default_factory=dict)

  def load(self) -> ModelData:
    """Reads the data files."""
    return ModelData.from_datasets(
        _open_netcdf(self.surface_path),
        {k: _open_netcdf(p) for k, p in self.scales.items()},
    )


def _open_netcdf(path: str) -> xarray.Dataset:
  """Reads the dataset at local path or fsspec URL `path` into memory.

  Local paths are opened by xarray with any engine it detects. URLs are read as
  netCDF files through fsspec.
  """
  if fsspec.utils.get_protocol(path) == 'file':
    return xarray.open_dataset(path).load()
  with fsspec.open(path, 'rb') as f:
    return xarray.open_dataset(f).load()


def scale_table(
    scalars: Mapping[str, float],
    profiles: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    dim: str,
) -> xarray.Dataset:
  """A scale table from scalars and `(ticks, values)` vertical profiles.

  Args:
    scalars: Scale of each variable that is constant in the vertical.
    profiles: Reference levels and scales of each variable that varies in the
      vertical.
    dim: Name of the reference level dimension, e.g. `sigma` or `pressure`.

  Returns:
    A dataset with a scalar variable per scalar and a variable along its own
    `{dim}_{variable}` dimension per profile.
  """
  data_vars = {k: xarray.DataArray(v) for k, v in scalars.items()}
  for key, (ticks, values) in profiles.items():
    ref_dim = f'{dim}_{key}'
    data_vars[key] = xarray.DataArray(
        list(values), dims=[ref_dim], coords={ref_dim: list(ticks)}
    )
  return xarray.Dataset(data_vars)


def scale_field(
    values: xarray.DataArray,
    levels: coordinates.SigmaLevels | coordinates.PressureLevels | None,
    interpolation_space: Literal['linear', 'log'],
) -> cx.Field:
  """Returns a scale of a scale table, interpolated to `levels`.

  Args:
    values: A scalar, or a vertical profile on reference levels.
    levels: Levels to interpolate a profile to. Unused for scalars.
    interpolation_space: Space a profile is interpolated in. Beyond its
      reference levels, a profile is constant.
  """
  if values.ndim == 0:
    return cx.field(float(values))
  if levels is None:
    raise ValueError(f'Scale {values.name!r} is a profile, but has no levels.')
  (dim,) = values.dims
  # Profiles carry their kind of level in their dimension name, see
  # `scale_table`, since sigma and pressure ticks are not comparable.
  kind = 'sigma' if isinstance(levels, coordinates.SigmaLevels) else 'pressure'
  if not str(dim).startswith(f'{kind}_'):
    raise ValueError(
        f'Profile {values.name!r} is along {dim!r}, but is used on {kind}'
        f' levels, which need a {kind}_ dimension.'
    )
  ticks = values[dim].values
  if not np.all(np.diff(ticks) > 0):
    raise ValueError(
        f'Profile {values.name!r} reference levels must be increasing, got'
        f' {list(ticks)}.'
    )
  return field_utils.reconstruct_1d_field_from_ref_values(
      levels,
      list(ticks),
      list(values.values),
      interpolation_space=interpolation_space,
  )


def standardize_from_normalized(
    table: xarray.Dataset,
    variables: Sequence[str],
    levels: coordinates.SigmaLevels | coordinates.PressureLevels,
    shifts: xarray.Dataset | None = None,
) -> transforms.StandardizeFields:
  """Maps unit-scale network outputs to physical values with a scale table.

  Args:
    table: Scale of each variable, a scalar or a vertical profile whose
      reference levels are interpolated in log space onto `levels`.
    variables: Variables to scale; each must be in `table`.
    levels: Vertical levels of profiled variables.
    shifts: Optional table of each variable's mean, by default zero. Profiles
      are interpolated linearly, since means may be zero or negative.

  Returns:
    A transform from unit-scale to physical values.
  """
  if missing := [v for v in variables if v not in table]:
    raise ValueError(
        f'Scale table has no scales for {missing}, available:'
        f' {sorted(map(str, table.data_vars))}.'
    )
  if shifts is None:
    shift_fields = {v: cx.field(0.0) for v in variables}
  else:
    if missing := [v for v in variables if v not in shifts]:
      raise ValueError(f'Shift table has no shifts for {missing}.')
    shift_fields = {
        v: scale_field(shifts[v], levels, 'linear') for v in variables
    }
  return transforms.StandardizeFields(
      shifts=shift_fields,
      scales={v: scale_field(table[v], levels, 'log') for v in variables},
      from_normalized=True,
  )
