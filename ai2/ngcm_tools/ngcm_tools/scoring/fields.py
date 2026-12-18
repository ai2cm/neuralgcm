"""The fields a checkpoint is scored on, and the layout forecasts and ERA5 are compared in.

A forecast (`forecasts`) and the ERA5 it is scored against are each an xarray Dataset with ERA5's variable names
and units, on ERA5's TL63 grid, at every lead in `LEAD_HOURS`:

  pressure-level variables  (LEAD_DIM, 'level', 'longitude', 'latitude'), at `LEVELS` (hPa)
  surface variables         (LEAD_DIM, 'longitude', 'latitude')

A forecast has a `MEMBER_DIM` ahead of these when it holds an ensemble. `PRECIPITATION` is accumulated over the 6 h
ending at each lead, so a forecast has none at lead 0: it is NaN there.
"""

import dataclasses

import xarray

LEAD_DIM = 'lead_hours'
MEMBER_DIM = 'member'
# every 6 h from the start to 7 days
LEAD_HOURS = tuple(range(0, 169, 6))

GEOPOTENTIAL = 'geopotential'
TEMPERATURE = 'temperature'
U_WIND = 'u_component_of_wind'
V_WIND = 'v_component_of_wind'
SPECIFIC_HUMIDITY = 'specific_humidity'
PRESSURE_VARIABLES = (
    GEOPOTENTIAL,
    TEMPERATURE,
    U_WIND,
    V_WIND,
    SPECIFIC_HUMIDITY,
)
TEMPERATURE_2M = '2m_temperature'
PRECIPITATION = 'total_precipitation_6hr'
SURFACE_VARIABLES = (TEMPERATURE_2M, PRECIPITATION)
# the ocean surface: forcings of most models, and prognostics of a coupled one (`released_v2`), NaN over land in ERA5.
# They are not scored, but a coupled model's free run is read by them.
SEA_SURFACE_TEMPERATURE = 'sea_surface_temperature'
SEA_ICE_COVER = 'sea_ice_cover'
OCEAN_VARIABLES = (SEA_SURFACE_TEMPERATURE, SEA_ICE_COVER)
# accumulated over the 6 h ending at each lead, so undefined at lead 0
ACCUMULATED_VARIABLES = (PRECIPITATION,)

_UNITS = {
    GEOPOTENTIAL: 'm2 s-2',
    TEMPERATURE: 'K',
    U_WIND: 'm s-1',
    V_WIND: 'm s-1',
    SPECIFIC_HUMIDITY: 'kg kg-1',
    TEMPERATURE_2M: 'K',
    PRECIPITATION: 'm',
    SEA_SURFACE_TEMPERATURE: 'K',
    SEA_ICE_COVER: '1',
}
_SHORT_NAMES = {
    GEOPOTENTIAL: 'z',
    TEMPERATURE: 't',
    U_WIND: 'u',
    V_WIND: 'v',
    SPECIFIC_HUMIDITY: 'q',
}


@dataclasses.dataclass(frozen=True)
class Field:
  """One variable, at one pressure level or at the surface.

  Attributes:
    variable: its ERA5 name.
    level: its pressure level (hPa), or None for a surface variable.
  """

  variable: str
  level: int | None = None

  def __post_init__(self):
    if (self.variable in PRESSURE_VARIABLES) != (self.level is not None):
      raise ValueError(
          f'{self.variable} takes a level if, and only if, it is one of'
          f' {PRESSURE_VARIABLES}'
      )
    if self.variable not in _UNITS:
      raise ValueError(
          f'unknown variable {self.variable}; known: {sorted(_UNITS)}'
      )

  @property
  def name(self) -> str:
    """Its short name, as logged: `z500`, `t850`, `t2m`, `tp6h`, `sst`, `siconc`."""
    if self.level is not None:
      return f'{_SHORT_NAMES[self.variable]}{self.level}'
    return {
        TEMPERATURE_2M: 't2m',
        PRECIPITATION: 'tp6h',
        SEA_SURFACE_TEMPERATURE: 'sst',
        SEA_ICE_COVER: 'siconc',
    }[self.variable]

  @property
  def units(self) -> str:
    return _UNITS[self.variable]

  def select(self, dataset: xarray.Dataset) -> xarray.DataArray:
    """This field of `dataset`, laid out as the module docstring gives."""
    values = dataset[self.variable]
    if self.level is not None:
      values = values.sel(level=self.level, drop=True)
    return values


def _at_levels(variable: str, levels: tuple[int, ...]) -> tuple[Field, ...]:
  return tuple(Field(variable, level) for level in levels)


# skill (RMSE and CRPS against lead time)
SKILL_FIELDS = (
    *(
        field
        for variable in PRESSURE_VARIABLES
        for field in _at_levels(variable, (200, 500, 850))
    ),
    Field(PRECIPITATION),
    Field(TEMPERATURE_2M),
)
# time-mean bias maps, at `BIAS_LEAD_HOURS`
BIAS_FIELDS = (
    Field(GEOPOTENTIAL, 500),
    Field(TEMPERATURE, 850),
    Field(SPECIFIC_HUMIDITY, 700),
    Field(SPECIFIC_HUMIDITY, 850),
    Field(U_WIND, 200),
    Field(PRECIPITATION),
    Field(TEMPERATURE_2M),
)
# days 1, 3 and 7
BIAS_LEAD_HOURS = (24, 72, 168)
# the pressure levels a forecast must hold
LEVELS = tuple(
    sorted({
        field.level
        for field in SKILL_FIELDS + BIAS_FIELDS
        if field.level is not None
    })
)
