"""The demo configuration at test resolution, as reference for configs.

`reference_model` builds the model of
`neuralgcm.training.ngcm_2_0.demo_hybrid_atmosphere_config` with the grids of
`test_utils.small_grids(separate_dycore=True)` and fewer pressure levels.
Configurations in this module build the same components from `neuralgcm.plus`
configs, with feature names chosen so features have the demo's output keys.
`MODEL_CONFIG` configures the whole demo model, and `plus_model` builds it
with the state of a reference model.
"""

from collections.abc import Collection, Mapping
import contextlib
import dataclasses
import functools
from typing import Any
from unittest import mock

import coordax as cx
import dacite
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import test_utils
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from terrax.core import coordinates
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import normalizations
from terrax.core import orographies as terrax_orographies
from terrax.core import parallelism
from terrax.core import random_processes

PRESSURE_LEVELS = (50.0, 200.0, 500.0, 850.0, 1000.0)
OCEAN_KEY = 'era5:ocean_surface'
START = '2020-01-01T00:00'

# Reference feature keys of the demo's merged features, by plus feature name.
FEATURE_RENAMES = {
    'learned_surface': 'learned_surface_features',
    'cnn_embeddings': 'cnn_embedding',
    'land_sea_ice_embedding': 'surface_embedding',
}

FEATURES: dict[str, dict[str, Any]] = {
    'lon_lat': {'type': 'latitude'},
    'radiation': {'type': 'radiation'},
    'orography': {'type': 'orography'},
    'orography_grad': {'type': 'orography_gradients'},
    'surface_covariates': {'type': 'land_sea_mask'},
    'learned_surface_features': {'type': 'learned', 'config': {'size': 8}},
    'cnn_embedding': {
        'type': 'level_cnn_embedding',
        'config': {
            'size': 32,
            'network': {'channels': [64, 64, 64, 64], 'kernel_size': 5},
        },
    },
    'surface_embedding': {
        'type': 'land_sea_ice_embedding',
        'config': {
            'size': 8,
            'network': {
                'type': 'epd',
                'config': {'hidden_size': 8, 'num_process_blocks': 1},
            },
            'forcing_key': OCEAN_KEY,
        },
    },
}
DEFAULT_FEATURES = [
    'lon_lat',
    'radiation',
    'orography',
    'orography_grad',
    'surface_covariates',
    'learned_surface_features',
]
EPD_384 = {
    'type': 'epd',
    'config': {'hidden_size': 384, 'num_process_blocks': 5},
}
_OBSERVATION_FEATURES = DEFAULT_FEATURES + ['surface_embedding']

# The demo model as a `ModelConfig` dict, as read from YAML.
MODEL_CONFIG = {
    'timesteps': {'timestep': '1h', 'dycore_substeps': 3},
    'grids': {
        'model': {'truncation': 31},
        'levels': {'n_levels': 8},
        'dycore': {'truncation': 30},
    },
    'dycore': {
        'filters': [
            {'timescale': '1.33333 minutes', 'order': 10, 'cutoff': 0.4},
            {'timescale': '40 minutes', 'order': 3, 'cutoff': 0.0},
        ],
        'conserve_global_mean': ['log_surface_pressure'],
    },
    'orography': {'correction_scale': 63.71},
    'features': FEATURES,
    'learned_physics': {
        'network': EPD_384,
        'tendency_scales': 'physics_tendency',
        'features': DEFAULT_FEATURES + ['cnn_embedding', 'surface_embedding'],
        'randomness': {'advance_grf': {}},
        'filter': {'timescale': '4 minutes', 'order': 10, 'cutoff': 0.4},
    },
    'shared_randomness': {'observe_grf': {}},
    'operators': {
        'era5:pressure': {
            'type': 'pressure_levels',
            'config': {
                'network': EPD_384,
                'variables': list(demo.CORE_PRESSURE_VARS),
                'correction_scales': 'pressure_correction',
                'pressure_levels': list(PRESSURE_LEVELS),
                'features': _OBSERVATION_FEATURES,
                'shared_randomness': ['observe_grf'],
            },
        },
        'era5:surface': {
            'type': 'surface',
            'config': {
                'network': EPD_384,
                'variables': list(demo.CORE_SURFACE_VARS),
                'means': 'surface_means',
                'stds': 'surface_stds',
                'water_budget': {'constrain': 'mean_evaporation_rate'},
                'features': _OBSERVATION_FEATURES,
                'shared_randomness': ['observe_grf'],
            },
        },
    },
    'tendency_diagnostics': {
        'p_plus_e': {'type': 'precipitation_plus_evaporation'},
        'precip_and_evap': {
            'type': 'precipitation_and_evaporation',
            'config': {
                'operator': 'era5:surface',
                'intervals': {'6hr': '6h'},
                'resolution': '1h',
            },
            'observed_as': 'era5:precip',
        },
    },
    'assimilation_sources': {
        'pressure': {
            'data_key': 'era5:pressure',
            'pressure_levels': list(PRESSURE_LEVELS),
            'correction': {
                'network': EPD_384,
                'correction_scales': 'assimilation_correction',
                'features': DEFAULT_FEATURES,
                'randomness': {'assimilate_grf': {}},
            },
        },
    },
    'remat': 'timestep',
}


def grids():
  return test_utils.small_grids(separate_dycore=True)


@contextlib.contextmanager
def small_grid_patches():
  """Makes the demo's grid and level constructors return the test's."""
  small = grids()
  levels = small.levels
  patches = [
      (coordinates.LonLatGrid, 'TL63', small.model.lon_lat_grid),
      (coordinates.SphericalHarmonicGrid, 'TL63', small.model.ylm_grid),
      (coordinates.LonLatGrid, 'construct', small.dycore.lon_lat_grid),
      (
          coordinates.SphericalHarmonicGrid,
          'with_wavenumbers',
          small.dycore.ylm_grid,
      ),
      (coordinates.SigmaLevels, 'equidistant', levels),
      (
          coordinates.PressureLevels,
          'with_era5_levels',
          coordinates.PressureLevels(PRESSURE_LEVELS),
      ),
  ]
  with contextlib.ExitStack() as stack:
    for cls, name, value in patches:
      stack.enter_context(
          mock.patch.object(
              cls, name, staticmethod(lambda *a, _v=value, **k: _v)
          )
      )
    yield


@functools.cache
def reference_model():
  """The demo model at test resolution, with placeholder data values."""
  with small_grid_patches():
    return demo.construct_model()


def scale_tables() -> dict[str, model_data_lib.xarray.Dataset]:
  """The demo's output scales as scale tables."""
  table = model_data_lib.scale_table
  return {
      'physics_tendency': table(
          demo._SIGMA_TENDENCY_SCALAR_STDS,
          demo._SIGMA_TENDENCY_VERTICAL_STDS,
          'sigma',
      ),
      'assimilation_correction': table(
          demo._SIGMA_CORRECTION_SCALAR_STDS,
          demo._SIGMA_CORRECTION_VERTICAL_STDS,
          'sigma',
      ),
      'pressure_correction': table(
          demo._PRESSURE_CORRECTION_SCALAR_STDS,
          demo._PRESSURE_CORRECTION_VERTICAL_STDS,
          'pressure',
      ),
      'surface_means': table(demo._SURFACE_STATE_MEANS, {}, 'sigma'),
      'surface_stds': table(demo._SURFACE_STATE_STDS, {}, 'sigma'),
  }


def model_data() -> model_data_lib.ModelData:
  return test_utils.model_data(grids().model.lon_lat_grid, scale_tables())


def orographies(data=None) -> orography_lib.Orographies:
  return orography_lib.OrographyConfig(correction_scale=63.71).build(
      grids(), data or model_data(), test_utils.SIM_UNITS, nnx.Rngs(0)
  )


def feature_parts(seed: int = 0) -> features_lib.FeatureParts:
  data = model_data()
  return features_lib.FeatureParts(
      grids=grids(),
      orography=orographies(data),
      data=data,
      sim_units=test_utils.SIM_UNITS,
      tracers=test_utils.TRACER_NAMES,
      physics_timestep=np.timedelta64(1, 'h'),
      rngs=nnx.Rngs(seed),
  )


def feature_configs(names=None) -> dict[str, features_lib.FeatureSelector]:
  names = list(FEATURES) if names is None else names
  return {
      n: features_lib.FeatureSelector(
          FEATURES[n]['type'], FEATURES[n].get('config', {})
      )
      for n in names
  }


def flat_state(module, renames: Mapping[Any, str] = FEATURE_RENAMES):
  """State leaves keyed by path, with path keys renamed by `renames`."""
  return {
      tuple(renames.get(k, k) for k in path): value
      for path, value in nnx.to_flat_state(nnx.state(module))
  }


def copy_state(
    source,
    target,
    renames: Mapping[str, str] = FEATURE_RENAMES,
    aliases: Mapping[tuple[Any, ...], tuple[Any, ...]] | None = None,
    ignore: Collection[str] = (),
):
  """Sets every variable of `target` to the value of `source`'s.

  Raises if the two modules' variables differ in paths, after renaming, or in
  types.

  Args:
    source: Module whose values to copy.
    target: Module with the same variables as `source`.
    renames: Renames of `source`'s path keys to `target`'s.
    aliases: Paths of `target` by renamed path of `source`, for variables
      shared by several submodules, which nnx lists only under the path that
      sorts first.
    ignore: Path keys of variables of either module left uncompared, such as
      those of submodules one module replaces by shared values.
  """
  aliases = aliases or {}
  kept = lambda path: not set(path) & set(ignore)
  expected = {
      aliases.get(path, path): value
      for path, value in flat_state(source, renames).items()
      if kept(path)
  }
  actual = {
      path: value
      for path, value in nnx.to_flat_state(nnx.state(target))
      if kept(path)
  }
  if set(expected) != set(actual):
    raise AssertionError(
        f'Only in source: {sorted(set(expected) - set(actual))}; only in'
        f' target: {sorted(set(actual) - set(expected))}'
    )
  for path, variable in actual.items():
    if type(variable) is not type(expected[path]):
      raise AssertionError(
          f'{path}: {type(variable).__name__} !='
          f' {type(expected[path]).__name__}'
      )
    variable.set_value(expected[path].get_value())


def randomize_statistics(module, seed: int = 0):
  """Sets normalization statistics to random, valid values."""
  rng = np.random.default_rng(seed)

  def random_like(field, low, high):
    return cx.field(
        rng.uniform(low, high, field.shape).astype(field.data.dtype),
        field.coordinate,
    )

  for _, variable in nnx.to_flat_state(nnx.state(module)):
    if isinstance(variable, normalizations.StreamingCounter):
      variable.set_value(
          {k: random_like(v, 10, 20) for k, v in variable.get_value().items()}
      )
    elif isinstance(variable, normalizations.StreamingValue):
      variable.set_value(
          {k: random_like(v, 0.5, 2) for k, v in variable.get_value().items()}
      )


def init_random_processes(module, seed: int = 0):
  """Samples every random process of `module`."""
  sample_random_processes(module, cx.field(jax.random.key(seed)))


def sample_random_processes(module, rng: cx.Field):
  """Samples random processes of `module` as `NnxAdapter.init_context` does.

  The reference model's `initialize_random_processes` samples all of its
  processes from one key, while the plus model gives learned physics and each
  initializer its own key, so the reference must be sampled per module.
  """
  processes = module_utils.retrieve_subclass_modules(
      module, random_processes.RandomProcessModule
  )
  keys = cx.cmap(lambda k: tuple(jax.random.split(k, len(processes))))(rng)
  for process, key in zip(processes, keys):
    process.unconditional_sample(key)


@dataclasses.dataclass(frozen=True)
class ModelRngs:
  physics: cx.Field
  shared: cx.Field
  initializer: cx.Field


def model_rngs(rng: cx.Field) -> ModelRngs:
  """Keys `Model.initial_state` derives from `rng`."""
  split = lambda n: lambda k: tuple(jax.random.split(k, n))
  physics, _, initializer, shared = cx.cmap(split(4))(rng)
  return ModelRngs(physics, shared, initializer)


def init_reference_random_processes(reference, rng: cx.Field):
  """Samples random processes of the reference as `plus_model` would."""
  rngs = model_rngs(rng)
  sample_random_processes(reference.learned_physics, rngs.physics)
  sample_random_processes(
      reference.assimilation_sources['pressure'].correction, rngs.initializer
  )
  [observe_rng] = cx.cmap(lambda k: tuple(jax.random.split(k, 1)))(rngs.shared)
  sample_random_processes(reference.operators['era5:pressure'], observe_rng)


def calibrated_reference_model(random_statistics: bool = True):
  """A copy of the reference with orographies of `model_data`.

  Args:
    random_statistics: Whether to set normalization statistics to random
      values, so that they are not all equal, rather than leave them empty.
  """
  reference = nnx.clone(reference_model())
  data = model_data()
  orographies = [
      *module_utils.retrieve_subclass_modules(
          reference, terrax_orographies.Orography
      ),
      *module_utils.retrieve_subclass_modules(
          reference, terrax_orographies.ModalOrography
      ),
  ]
  for module in orographies:
    module.update_from_xarray(
        data.surface,
        sim_units=test_utils.SIM_UNITS,
        data_ylm_map=grids().model,
    )
  if random_statistics:
    randomize_statistics(reference)
  return reference


def model_config(**overrides) -> model_lib.ModelConfig:
  return dacite.from_dict(
      model_lib.ModelConfig,
      MODEL_CONFIG | overrides,
      config=dacite.Config(strict=True),
  )


_FEATURE_MODULES = ('transforms', 0, 'feature_modules')


def _land_sea_mask_alias(prefix):
  """Alias of the demo's land/sea mask, shared by two of its features."""
  features = prefix + _FEATURE_MODULES
  return {
      features
      + (
          'surface_embedding',
          'land_sea_mask_transform',
          'features',
          'land_sea_mask',
      ): features + ('surface_covariates', 'features', 'land_sea_mask')
  }


def plus_model(reference) -> model_lib.Model:
  """The model of `MODEL_CONFIG`, with the state of `reference`."""
  config = model_config()
  parts = config._build_parts(parallelism.Mesh(), model_data(), nnx.Rngs(0))
  components = config._build_components(parts)
  renames = FEATURE_RENAMES
  copy_state(
      reference.learned_physics,
      components.learned_physics,
      renames | {'randomness': 'advance_grf'},
      aliases=_land_sea_mask_alias(('features_transform',)),
  )
  copy_state(
      reference.assimilation_sources['pressure'].correction,
      components.assimilation_corrections['pressure'].module,
      renames | {'randomness': 'assimilate_grf'},
  )
  # The demo's operators read their own instance of a random process and the
  # diagnostic they are constrained by, which are shared values here.
  observation_renames = renames | {'sea_ice_embedding': 'surface_embedding'}
  ignore = ('randomness', 'observe_grf', 'p_plus_e_diagnostic')
  operator_features = {
      'era5:pressure': ('observation_correction', 'transforms', 0),
      'era5:surface': ('transform',) + ('transforms', 0) * 2,
  }
  for key, prefix in operator_features.items():
    copy_state(
        reference.operators[key],
        components.operators[key],
        observation_renames,
        aliases=_land_sea_mask_alias(prefix + ('inputs_transform',)),
        ignore=ignore,
    )
  return config._assemble(parts, components)


def forcings(hours: int = 8) -> dict[str, dict[str, cx.Field]]:
  """Sea surface temperature and sea ice cover, NaN over land, hourly."""
  grid = grids().model.lon_lat_grid
  timedelta = coordinates.TimeDelta(np.arange(hours, dtype='timedelta64[h]'))
  time = jdt.to_datetime(START) + jdt.to_timedelta(1, 'h') * np.arange(hours)
  lat = np.deg2rad(np.asarray(grid.fields['latitude'].data))
  lon = np.deg2rad(np.asarray(grid.fields['longitude'].data))
  offsets = np.arange(hours)[:, None, None]
  land = (np.sin(lon)[:, None] * np.cos(2 * lat)[None, :] > 0.3)[None]
  sst = 280.0 + 15 * np.cos(lat)[None, None, :] + 0.1 * offsets
  sst = np.where(land, np.nan, sst * np.ones((1,) + grid.shape))
  ice = np.clip(np.abs(np.sin(lat))[None, None, :] - 0.6, 0, 1) * np.ones(
      (hours,) + grid.shape
  )
  ice = np.where(land, np.nan, ice)
  volume = cx.coords.compose(timedelta, grid)
  return {
      OCEAN_KEY: {
          'sea_surface_temperature': cx.field(sst, volume),
          'sea_ice_cover': cx.field(ice, volume),
          'time': cx.field(time, timedelta),  # pyrefly: ignore[bad-argument-type]
      }
  }


def set_forcings(module, values=None):
  values = forcings() if values is None else values
  for m in module_utils.retrieve_subclass_modules(
      module, dynamic_io.DynamicInputSlice
  ):
    m.update_dynamic_inputs(values)


def prognostics(hours: int = 1) -> dict[str, cx.Field]:
  """Model prognostics with time, `hours` after the forcings start."""
  time = jdt.to_datetime(START) + jdt.to_timedelta(hours, 'h')
  time_field = cx.field(time)  # pyrefly: ignore[bad-argument-type]
  return test_utils.initial_state(grids()) | {'time': time_field}
