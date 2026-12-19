"""The demo configuration at test resolution, as reference for configs.

`reference_model` builds the model of
`neuralgcm.training.ngcm_2_0.demo_hybrid_atmosphere_config` with the grids of
`test_utils.small_grids(separate_dycore=True)` and fewer pressure levels.
`MODEL_CONFIG` is the model of `configs/demo.yaml` on the same grids and
levels, whose feature names give features the demo's output keys, and
`plus_model` builds it with the state of a reference model. Tests of the two
models' equivalence therefore check `configs/demo.yaml` at test resolution.
"""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import copy
import functools
import os
from typing import Any
from unittest import mock

import coordax as cx
import dacite
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.plus import build_context as build_context_lib
from neuralgcm.plus import features as features_lib
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import orography as orography_lib
from neuralgcm.plus import random_fields as random_fields_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps as timesteps_lib
from neuralgcm.plus.scripts import make_demo_model_data
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from terrax.core import coordinates
from terrax.core import dynamic_io
from terrax.core import module_utils
from terrax.core import normalizations
from terrax.core import orographies as terrax_orographies
from terrax.core import parallelism
from terrax.core import random_processes
from terrax.core import typing as terrax_typing
import yaml

PRESSURE_LEVELS = (50.0, 200.0, 500.0, 850.0, 1000.0)
OCEAN_KEY = 'era5:ocean_surface'
START = '2020-01-01T00:00'
DEMO_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), 'configs', 'demo.yaml'
)

# Feature names of the plus model, by the reference's feature module names.
FEATURE_RENAMES = {
    'radiation': 'toa_insolation',
    'learned_surface': 'learned_surface_features',
    'cnn_embeddings': 'cnn_embedding',
    'land_sea_ice_embedding': 'surface_embedding',
    'sea_ice_embedding': 'surface_embedding',
}
# Variables the plus model keeps out of its modules: the simulation state is
# explicit, and forcings are sliced by the caller.
_STATE_VARIABLES = (
    terrax_typing.SimulationVariable,
    terrax_typing.DynamicInput,
)


def demo_training() -> dict[str, Any]:
  """A fresh copy of `configs/demo.yaml`, as read from YAML."""
  with open(DEMO_CONFIG_PATH) as f:
    return yaml.safe_load(f)


def _at_test_resolution(model: dict[str, Any]) -> dict[str, Any]:
  """`model` on the grids of `grids()` and on `PRESSURE_LEVELS`."""
  model = copy.deepcopy(model)
  model['grids'] = {
      'model': {'truncation': 31},
      'levels': {'n_levels': 8},
      'dycore': {'truncation': 30},
  }
  levels = list(PRESSURE_LEVELS)
  model['operators']['era5:pressure']['config']['pressure_levels'] = levels
  model['assimilation_sources']['pressure']['pressure_levels'] = levels
  return model


# The demo model of `configs/demo.yaml` at test resolution, as read from YAML.
MODEL_CONFIG = _at_test_resolution(demo_training()['model'])
FEATURES = MODEL_CONFIG['features']
# Names of the features that every learned component of the demo reads.
DEFAULT_FEATURE_NAMES = MODEL_CONFIG['feature_groups']['common']
# The demo's random fields, in the order their keys are split in, and the module
# of the reference model that holds the random process of each.
RANDOM_FIELD_MODULES = {
    'advance_grf': lambda reference: reference.learned_physics,
    'observe_grf': lambda reference: reference.operators['era5:pressure'],
    'assimilate_grf': lambda reference: (
        reference.assimilation_sources['pressure'].correction
    ),
}
if list(MODEL_CONFIG['random_fields']) != list(RANDOM_FIELD_MODULES):
  raise AssertionError(
      'RANDOM_FIELD_MODULES must list the random fields of configs/demo.yaml'
      ' in order.'
  )
EPD_384 = MODEL_CONFIG['learned_physics']['network']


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


def model_data() -> model_data_lib.ModelData:
  return test_utils.model_data(
      grids().model.lon_lat_grid, make_demo_model_data.scale_tables()
  )


def orographies(data=None) -> orography_lib.Orographies:
  return orography_lib.OrographyConfig(correction_scale=63.71).build(
      grids(), data or model_data(), test_utils.SIM_UNITS, nnx.Rngs(0)
  )


def build_context(
    seed: int = 0,
    random_fields: Mapping[str, random_fields_lib.RandomFieldConfig] | None = (
        None
    ),
) -> build_context_lib.BuildContext:
  """A build context on `grids()` with a one hour physics timestep.

  Args:
    seed: Seed of the parameter initialization.
    random_fields: Configurations of the model's random fields, by default
      none.
  """
  data = model_data()
  timesteps = timesteps_lib.TimestepsConfig(timestep='1h').build()
  return build_context_lib.BuildContext(
      grids=grids(),
      orography=orographies(data),
      data=data,
      sim_units=test_utils.SIM_UNITS,
      tracers=test_utils.TRACER_NAMES,
      timesteps=timesteps,
      random_fields={
          k: c.build(grids(), timesteps.physics_timestep, test_utils.SIM_UNITS)
          for k, c in (random_fields or {}).items()
      },
      feature_groups={},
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


Path = tuple[Any, ...]


def copy_state(source, target, rewrite: Callable[[Path], Path | None]):
  """Sets every variable of `target` to the value of `source`'s.

  Simulation state and dynamic inputs of `source` are skipped, since the plus
  model holds neither. Raises unless the other variables of `source`, at the
  paths `rewrite` gives them, are those of `target`, with the same types and
  shapes.

  Args:
    source: Module whose values to copy.
    target: Module with the variables of `source`.
    rewrite: The path in `target` of a variable at a path of `source`, or None
      for a variable not to copy.
  """
  expected = {}
  for path, value in nnx.to_flat_state(nnx.state(source)):
    if isinstance(value, _STATE_VARIABLES):
      continue
    if (new_path := rewrite(path)) is not None:
      expected[new_path] = value
  actual = dict(nnx.to_flat_state(nnx.state(target)))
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
    shapes = [np.shape(x) for x in jax.tree.leaves(variable.get_value())]
    expected_shapes = [
        np.shape(x) for x in jax.tree.leaves(expected[path].get_value())
    ]
    if shapes != expected_shapes:
      raise AssertionError(f'{path}: shapes {shapes} != {expected_shapes}')
    variable.set_value(expected[path].get_value())


def feature_path(path: Path) -> Path | None:
  """Path in `ComponentFeatures` of a path in a reference feature module dict.

  The reference's random processes are skipped: the plus model holds them as
  its random fields, outside the components that read them.

  Args:
    path: Path below the reference's `feature_modules`.
  """
  name, *rest = path
  if name == 'randomness':
    return None
  # The demo shares one land/sea mask instance between the surface covariates
  # and the surface embedding, which nnx lists only under the surface
  # covariates of the plus model.
  if rest[:1] == ['land_sea_mask_transform']:
    return ('computes', 'surface_covariates', 'transform', *rest[1:])
  return ('computes', FEATURE_RENAMES.get(name, name), 'transform', *rest)


def column_network_path(path: Path) -> Path | None:
  """Path in a `ColumnNetwork` of a path in a reference column network."""
  if path[:4] == ('inputs_transform', 'transforms', 0, 'feature_modules'):
    new_path = feature_path(path[4:])
    return None if new_path is None else ('features', *new_path)
  return ('tower', *path)


def learned_physics_path(path: Path) -> Path | None:
  """Path in `LearnedPhysics` of a path in the reference's learned physics."""
  if path[:4] == ('features_transform', 'transforms', 0, 'feature_modules'):
    new_path = feature_path(path[4:])
    return None if new_path is None else ('features', *new_path)
  if path[:3] == ('features_transform', 'transforms', 1):
    return ('parameterization', 'features_transform', 'transforms', 0) + (
        path[3:]
    )
  return ('parameterization', *path)


def _pressure_operator_path(path: Path) -> Path | None:
  prefix = ('observation_correction', 'transforms')
  if path[:3] == prefix + (0,):
    new_path = column_network_path(path[3:])
    return None if new_path is None else ('correction', *new_path)
  if path[:3] == prefix + (1,):
    return ('correction_scaling', *path[3:])
  raise ValueError(f'Unexpected path {path}')


def _surface_operator_path(path: Path) -> Path | None:
  prefix = ('transform', 'transforms', 0, 'transforms')
  if path[:5] == prefix + (0,):
    new_path = column_network_path(path[5:])
    return None if new_path is None else ('network', *new_path)
  if path[:5] == prefix + (1,):
    return ('standardization', *path[5:])
  raise ValueError(f'Unexpected path {path}')


def _random_process_path(path: Path) -> Path | None:
  """Path in a `RandomField` of the reference's random process, if any."""
  if 'random_process' not in path:
    return None
  return ('process', *path[path.index('random_process') + 1 :])


def copy_random_process(source, field: random_fields_lib.RandomField):
  """Sets `field` to the one random process of the reference module `source`."""
  copy_state(source, field, _random_process_path)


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
  """Samples random processes of `module` as `NnxAdapter.init_context` does."""
  processes = module_utils.retrieve_subclass_modules(
      module, random_processes.RandomProcessModule
  )
  keys = cx.cmap(lambda k: tuple(jax.random.split(k, len(processes))))(rng)
  for process, key in zip(processes, keys):
    process.unconditional_sample(key)


def sample_reference_process(module, rng: cx.Field):
  """Samples the one random process of `module` as a random field given `rng`."""
  [process] = module_utils.retrieve_subclass_modules(
      module, random_processes.RandomProcessModule
  )
  process.unconditional_sample(rng)


def random_field_rngs(
    rng: cx.Field, names: Sequence[str] = tuple(RANDOM_FIELD_MODULES)
) -> dict[str, cx.Field]:
  """Keys `Model.initial_state` gives random fields `names` from `rng`."""
  split = lambda k: tuple(jax.random.split(k, len(names)))
  return dict(zip(names, cx.cmap(split)(rng)))


def init_reference_random_processes(reference, rng: cx.Field):
  """Samples random processes of the reference as `plus_model` would.

  The reference model's `initialize_random_processes` samples all of its
  processes from one key in the order it finds them, while the plus model
  splits its key between its random fields in their configured order, so
  each process of the reference is given the key of its random field.
  """
  for name, key in random_field_rngs(rng).items():
    sample_reference_process(RANDOM_FIELD_MODULES[name](reference), key)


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


def plus_model(
    reference,
    config: model_lib.ModelConfig | None = None,
    data: model_data_lib.ModelData | None = None,
) -> model_lib.Model:
  """The model of `config` with the state of `reference`.

  Args:
    reference: Demo model to copy the state of.
    config: Configuration of the model, by default `model_config()`.
    data: Model data to build the model from, by default `model_data()`.
  """
  if config is None:
    config = model_config()
  if data is None:
    data = model_data()
  context = config.build_context(parallelism.Mesh(), data, nnx.Rngs(0))
  components = config.build_components(context)
  copy_state(
      reference.learned_physics,
      components.learned_physics,
      learned_physics_path,
  )
  copy_state(
      reference.assimilation_sources['pressure'].correction,
      components.assimilation_corrections['pressure'].module,
      column_network_path,
  )
  copy_state(
      reference.operators['era5:pressure'],
      components.operators['era5:pressure'],
      _pressure_operator_path,
  )
  copy_state(
      reference.operators['era5:surface'],
      components.operators['era5:surface'],
      _surface_operator_path,
  )
  # The reference's random processes are the plus model's random fields.
  for name, module in RANDOM_FIELD_MODULES.items():
    copy_random_process(module(reference), components.random_fields[name])
  return config.assemble(context, components)


def forcings(
    hours: int = 8, grid: coordinates.LonLatGrid | None = None
) -> dict[str, dict[str, cx.Field]]:
  """Sea surface temperature and sea ice cover, NaN over land, hourly.

  Args:
    hours: Number of hourly times.
    grid: Grid of the values. Defaults to the model grid of `grids()`.
  """
  grid = grid or grids().model.lon_lat_grid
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


def prognostics(
    hours: int = 1, model_grids: grids_lib.ModelGrids | None = None
) -> dict[str, cx.Field]:
  """Model prognostics with time, `hours` after the forcings start.

  Args:
    hours: Hours after the forcings start.
    model_grids: Grids of the prognostics. Defaults to `grids()`.
  """
  time = jdt.to_datetime(START) + jdt.to_timedelta(hours, 'h')
  time_field = cx.field(time)  # pyrefly: ignore[bad-argument-type]
  state = test_utils.initial_state(model_grids or grids())
  return state | {'time': time_field}
