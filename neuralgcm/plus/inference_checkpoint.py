"""Inference checkpoints: all that is needed to build a trained `Model`.

An inference checkpoint is a directory holding a model's configuration, its
constants (the moving average of its parameters over training, normalization
statistics and every other variable of the model, whose modules hold no
simulation state) and the model data it was built from. `load` builds the
model from the checkpoint alone, without the training configuration or the
files the model data was read from. It does not hold the parameters being
optimized or the optimizer state, so training cannot resume from it: that is
what training checkpoints are for.

Layout
------

The directory is an orbax checkpoint of two items:

- `config`: JSON with
  - `format_version`: the `FORMAT_VERSION` the checkpoint was written with;
  - `model`: the `ModelConfig`, as `dataclasses.asdict` gives it, without
    `remat`, which is chosen for the devices a model runs on and is given to
    `load` instead;
  - `model_data`: the dimensions, attributes and types of the variables of
    the model data's surface dataset (`surface`) and of each scale table
    (`scales`, by table name), as `xarray.Dataset.to_dict(data=False)` gives
    them;
  - `variables`: for each array under `arrays/variables` by name, the
    dimension names of the coordax `Field` whose data it is, or null if the
    variable holds a plain array.
- `arrays`: arrays, nested by the `/`-separated parts of their names:
  - `variables/<name>`: the model's constants, all of its variables, with
    the parameters among them replaced by those given to `save`;
  - `model_data/surface/<variable>` and
    `model_data/scales/<table>/<variable>`: the model data.

Custom metadata saved with the checkpoint, such as the git commit of the code
that saved it and the step of training, is read by `custom_metadata`. It is
not needed to load the model.

Names of variables
------------------

A variable is named by its path in the model: the attribute names of the
modules it is in and its own, with the key or position of each module or
variable held in a dict or list, joined by `/`, such as
`atmosphere_step/learned_physics/features/computes/surface_embedding/transform/land_transform/tower/neural_net/decode/kernel`.
A variable whose value is an array or a coordax `Field` is stored as one array
under its name: of a field, its `data`, whose coordinates at load are those of
the model built from the config, checked against the stored dimension names. A
variable whose value is a dict, such as normalization statistics by input
name, is stored as one array or field data per entry, named
`<variable name>/<key>`. No other value can be saved. Names do not depend on
how jax or coordax flatten values, nor on the order in which variables are
traversed, since arrays are matched to variables by name.

Names do depend on the model's attribute paths: renaming or moving a module or
variable attribute, a dict key of one, or the position of one in a list,
renames the arrays under it, and old checkpoints then fail to load with an
error naming the missing and unexpected arrays.

Compatibility
-------------

Checkpoints must stay loadable by future code. `FORMAT_VERSION` must be
increased, with a migration from the previous version in `_MIGRATIONS`, for

- a change to the layout above;
- an incompatible change to `ModelConfig`: a field (at any depth) or a
  registry `type` name removed or renamed, or a change in meaning of a stored
  value. The stored config is read with strict dacite, so a removed or renamed
  key raises. A new field needs no new version if its default reproduces the
  models of checkpoints written before it;
- a change to a model's attribute paths that renames its variables (see
  above), or to what a variable's value holds.

A migration takes the `config` item and the arrays of a checkpoint of one
version and returns them as the next version holds them; `load` applies them
in turn up to `FORMAT_VERSION`, before reading the config with dacite. A
checkpoint of a newer version than `FORMAT_VERSION` raises.

`testdata/inference_checkpoint_v<version>` holds a small checkpoint of each
format version with digests of its model's constants and the outputs of a
step of its model when written, which tests load and compare with current
code. Write one for a new version with
`python -m neuralgcm.plus.inference_checkpoint_test_utils`, and keep those of
earlier versions: never rewrite one of an existing version.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any

import coordax as cx
import dacite
from flax import nnx
import jax
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
import numpy as np
import orbax.checkpoint as ocp
from terrax.core import parallelism
import xarray

# Version of the layout and contents described in the module docstring.
FORMAT_VERSION = 1

_CONFIG = 'config'
_ARRAYS = 'arrays'
_VARIABLES = 'variables'
_MODEL_DATA = 'model_data'
_SURFACE = 'surface'
_SCALES = 'scales'

# Arrays by name, nested by the parts of the names.
_Arrays = dict[str, Any]
# The `config` item of a checkpoint.
_Metadata = dict[str, Any]
# Migrates a checkpoint, its `config` item and arrays, to the next version.
_Migration = Callable[[_Metadata, _Arrays], tuple[_Metadata, _Arrays]]

# Migrations by the format version they migrate from. There are none yet:
# version 1 is the first.
_MIGRATIONS: dict[int, _Migration] = {}

# Values of a variable stored as one array: arrays, and coordax fields.
_Entry = Any

# terrax's checkpoints (`terrax.core.checkpointing`) are not used: its
# `save_checkpoint` takes an `api.Model` with the Fiddle config it rebuilds
# the model from, so it cannot hold a dacite `ModelConfig`. Its state
# handling would not fit either. It saves the model's variables other than
# simulation state and dynamic inputs, which a plus model's modules do not
# hold, so the same variables as here, as the pytree of an `nnx.State` with orbax's
# `PyTreeSave`, and restores into that pytree with `construct_restore_args`.
# Its keys are pytree paths, which for a field-valued variable end in the
# indices of coordax's flattening of `Field`, and the restore casts to the
# dtypes of the model built at load, whereas here arrays are named by variable
# (see the module docstring) and dtypes are checked, as jax computes with them,
# rather than cast. Nor is `parallelism.shard_module_states(model, mesh=None)`,
# which terrax uses to unshard arrays onto one device before saving:
# `np.asarray` copies them to the host, which serves as well, and both need
# arrays that the process can address in full.


def _json(value: Any) -> Any:
  """Returns `value` as JSON holds it, with numpy values as Python ones."""
  # `value` is a dataset structure or config of untyped nested values; JSON
  # has no tuples or numpy values, so they are converted by type.
  if isinstance(value, Mapping):
    return {str(k): _json(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json(v) for v in value]
  # Attributes of datasets read from netCDF are numpy scalars and arrays.
  if isinstance(value, (np.ndarray, np.generic)):
    return value.tolist()
  return value


def _name(parts: Any) -> str:
  """Returns the name of the array at path `parts`, the parts joined by `/`.

  Raises:
    ValueError: If a part is empty or contains `/`, so that the name would be
      ambiguous.
  """
  parts = [str(p) for p in parts]
  if bad := [p for p in parts if not p or '/' in p]:
    raise ValueError(
        f'Cannot name an array at path {parts}: parts {bad} are empty or'
        ' contain "/".'
    )
  return '/'.join(parts)


def _nested(arrays: Mapping[str, Any]) -> _Arrays:
  """Returns `arrays` by name, nested by the parts of the names.

  Raises:
    ValueError: If a name is also the start of another, as when one variable
      is held under the path of another, so that they cannot both be nested.
  """
  nested: _Arrays = {}
  for name, array in arrays.items():
    *parents, last = name.split('/')
    entry = nested
    for part in parents:
      entry = entry.setdefault(part, {})
      if not isinstance(entry, dict):
        raise ValueError(f'Array names collide: {name!r} is under another.')
    if last in entry:
      raise ValueError(f'Array names collide: {name!r} is above another.')
    entry[last] = array
  return nested


def _flat(arrays: _Arrays, prefix: str = '') -> dict[str, Any]:
  """Returns the arrays `_nested` nested, by name."""
  flat = {}
  for key, value in arrays.items():
    # Arrays are nested in dicts, as `_nested` nests them.
    if isinstance(value, dict):
      flat |= _flat(value, f'{prefix}{key}/')
    else:
      flat[f'{prefix}{key}'] = value
  return flat


# Variable values are untyped. Those of terrax modules are arrays (jax or
# numpy), coordax fields, or dicts of them, which are stored differently, so
# the functions below tell them apart by type.


def _entries(value: Any, path: tuple[Any, ...]) -> dict[str, _Entry]:
  """Returns the arrays and fields of the value of a variable at `path`.

  Raises:
    ValueError: If a dict value has a key that is not a string, since keys
      such as `1` and `'1'` would give the same name.
  """
  if isinstance(value, Mapping):
    if bad := [k for k in value if not isinstance(k, str)]:
      raise ValueError(
          f'Cannot name the arrays of variable {_name(path)!r}: its keys'
          f' {bad} are not strings.'
      )
    return {_name([*path, k]): v for k, v in value.items()}
  return {_name(path): value}


def _array_and_dims(
    entry: _Entry, name: str
) -> tuple[Any, list[str | None] | None]:
  """Returns the array of `entry`, and its dimension names if a field."""
  if isinstance(entry, cx.Field):
    return entry.data, list(entry.dims)
  if isinstance(entry, (np.ndarray, jax.Array)):
    return entry, None
  raise TypeError(
      f'Variable {name!r} holds a {type(entry).__name__}, which inference'
      ' checkpoints cannot store: only arrays, coordax fields and dicts of'
      ' them.'
  )


def _variable_entries(state: nnx.State) -> dict[str, _Entry]:
  """Returns the arrays and fields of the variables of `state`, by name."""
  entries = {}
  for path, variable in nnx.to_flat_state(state):
    entries |= _entries(variable.get_value(), path)
  return entries


def _placed(current: Any, saved: np.ndarray) -> Any:
  """Returns `saved` as a value of a model's variable that is `current`."""
  # A built model's constants are jax arrays, which are placed as the model
  # placed them, or numpy arrays, which stay numpy: jax would cast float64
  # values to float32.
  if isinstance(current, jax.Array):
    return jax.device_put(saved, current.sharding)
  return saved


def _restored(entry: _Entry, saved: np.ndarray) -> _Entry:
  """Returns `entry` of a built model with its array replaced by `saved`."""
  if isinstance(entry, cx.Field):
    return cx.Field(_placed(entry.data, saved), entry.dims, entry.axes)
  return _placed(entry, saved)


def _check_arrays(
    entries: Mapping[str, _Entry],
    dims: Mapping[str, Any],
    saved: Mapping[str, np.ndarray],
) -> None:
  """Raises if `saved` arrays do not match the `entries` of a built model.

  Args:
    entries: Arrays and fields of the model's constants, by name.
    dims: Dimension names of the saved arrays, by name, see `_array_and_dims`.
    saved: The saved arrays, by name.
  """
  if entries.keys() != saved.keys():
    raise ValueError(
        'The variables of the checkpoint do not match the model it describes:'
        f' missing {sorted(entries.keys() - saved.keys())}, unexpected'
        f' {sorted(saved.keys() - entries.keys())}.'
    )
  for name, entry in entries.items():
    array, expected_dims = _array_and_dims(entry, name)
    found = saved[name]
    if dims.get(name) != expected_dims:
      raise ValueError(
          f'The checkpoint holds variable {name!r} with dimensions'
          f' {dims.get(name)}, but the model it describes has {expected_dims}.'
      )
    if found.shape != array.shape:
      raise ValueError(
          f'The checkpoint holds variable {name!r} of shape {found.shape},'
          f' but the model it describes has shape {array.shape}.'
      )
    # A built model may hold numpy constants of types jax converts when it
    # computes with them, as from float64 to float32, and so does training,
    # whose calibration sets constants from a jitted computation.
    if jax.dtypes.canonicalize_dtype(found.dtype) != (
        jax.dtypes.canonicalize_dtype(array.dtype)
    ):
      raise ValueError(
          f'The checkpoint holds variable {name!r} of type {found.dtype},'
          f' but the model it describes has type {array.dtype}.'
      )


def _set_constants(
    model: model_lib.Model, dims: Mapping[str, Any], saved: _Arrays
) -> None:
  """Sets the constants of `model` from the arrays of a checkpoint.

  Args:
    model: The model, updated in place.
    dims: The `variables` entry of the checkpoint's `config` item.
    saved: The arrays of the checkpoint's `variables`, nested by name.
  """
  state = nnx.state(model)
  flat_saved = _flat(saved)
  _check_arrays(_variable_entries(state), dims, flat_saved)
  updates = []
  for path, variable in nnx.to_flat_state(state):
    value = variable.get_value()
    if isinstance(value, Mapping):  # See `_entries`.
      value = {
          k: _restored(v, flat_saved[_name([*path, k])])
          for k, v in value.items()
      }
    else:
      value = _restored(value, flat_saved[_name(path)])
    updates.append((path, variable.replace(value)))
  nnx.update(model, nnx.from_flat_state(updates))


def _dataset_parts(dataset: xarray.Dataset) -> tuple[dict, _Arrays]:
  """Returns the structure of `dataset` as JSON, and its arrays by variable."""
  arrays = {}
  for name, variable in dataset.variables.items():
    if variable.dtype.kind not in 'fiub':
      raise ValueError(
          f'Model data variable {name!r} has type {variable.dtype}; only'
          ' numbers and booleans can be saved.'
      )
    arrays[_name([name])] = np.asarray(variable.values)
  return _json(dataset.to_dict(data=False)), arrays


def _dataset(structure: dict, arrays: _Arrays) -> xarray.Dataset:
  """Returns the dataset `_dataset_parts` took apart."""
  structure = dict(structure)
  for group in ('coords', 'data_vars'):
    structure[group] = {
        name: entry | {'data': arrays[name]}
        for name, entry in structure[group].items()
    }
  return xarray.Dataset.from_dict(structure)


# Fields of a model configuration that are chosen for the devices a model
# runs on rather than learned with its parameters, so `load` takes them from
# its caller instead of storing them.
_LAUNCH_FIELDS = ('remat',)


def _stored_config(config: model_lib.ModelConfig) -> dict[str, Any]:
  """Returns the fields of `config` an inference checkpoint stores."""
  stored = dataclasses.asdict(config)
  return {k: v for k, v in stored.items() if k not in _LAUNCH_FIELDS}


def model_config_record(config: model_lib.ModelConfig) -> dict[str, Any]:
  """Returns `config` as checkpoints record it, as JSON.

  The record is the `format_version` and `model` entries of the `config` item
  of an inference checkpoint, see the module docstring. Training checkpoints
  record their model config the same way.
  """
  return {
      'format_version': FORMAT_VERSION,
      'model': _json(_stored_config(config)),
  }


def model_config_from_record(
    record: Mapping[str, Any], remat: model_lib.Remat
) -> model_lib.ModelConfig:
  """Returns the config of a `model_config_record` of `FORMAT_VERSION`.

  Args:
    record: The record, read with strict dacite.
    remat: Granularity of rematerialization of the config, which records do
      not hold, see `load`.

  Raises:
    ValueError: If the record is of another format version: this reads only
      records that need no migration.
  """
  if (version := record.get('format_version')) != FORMAT_VERSION:
    raise ValueError(
        f'The model config record has format version {version!r}, but this'
        f' reads only version {FORMAT_VERSION}.'
    )
  return dacite.from_dict(
      model_lib.ModelConfig,
      record['model'] | {'remat': remat},
      config=dacite.Config(strict=True),
  )


def save(
    path: str,
    config: model_lib.ModelConfig,
    model_data: model_data_lib.ModelData,
    model: model_lib.Model,
    parameters: nnx.State,
    custom_metadata: Mapping[str, Any],
) -> None:
  """Saves an inference checkpoint of a model to `path`.

  Arrays are copied to the host and saved unsharded, so the checkpoint loads
  on any devices. This supports single-process runs only: an array sharded
  over the devices of several processes cannot be copied to one host.

  Args:
    path: Directory of the checkpoint, which must not exist. It is passed to
      orbax unchanged.
    config: Configuration of `model`.
    model_data: Data `model` was built from.
    model: The model, whose constants other than parameters are saved, such
      as its normalization statistics.
    parameters: Parameters to save in place of those of `model`, as
      `nnx.state(model, nnx.Param)` holds them: of a training state, the
      moving average `ema_params`.
    custom_metadata: Custom metadata saved with the checkpoint, which
      `custom_metadata` reads, such as the git commit of the code and the
      step of training. JSON.
  """
  expected = {p for p, _ in nnx.to_flat_state(nnx.state(model, nnx.Param))}
  given = {p for p, _ in nnx.to_flat_state(parameters)}
  if given != expected:
    raise ValueError(
        'The parameters given are not those of the model: missing'
        f' {sorted(map(_name, expected - given))}, unexpected'
        f' {sorted(map(_name, given - expected))}.'
    )
  state = nnx.merge_state(nnx.state(model), parameters)
  variables, dims = {}, {}
  for name, entry in _variable_entries(state).items():
    array, dims[name] = _array_and_dims(entry, name)
    variables[name] = np.asarray(array)
  surface_structure, surface_arrays = _dataset_parts(model_data.surface)
  scales = {k: _dataset_parts(v) for k, v in model_data.scales.items()}
  metadata = {
      **model_config_record(config),
      _MODEL_DATA: {
          _SURFACE: surface_structure,
          _SCALES: {k: structure for k, (structure, _) in scales.items()},
      },
      _VARIABLES: dims,
  }
  arrays = {
      _VARIABLES: _nested(variables),
      _MODEL_DATA: {
          _SURFACE: surface_arrays,
          _SCALES: {k: arrays for k, (_, arrays) in scales.items()},
      },
  }
  with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
    checkpointer.save(
        path,
        ocp.args.Composite(**{
            _CONFIG: ocp.args.JsonSave(_json(metadata)),
            _ARRAYS: ocp.args.StandardSave(arrays),
        }),
        custom_metadata=dict(custom_metadata),
    )


def custom_metadata(path: str) -> Mapping[str, Any]:
  """Returns the custom metadata saved with the checkpoint at `path`.

  Empty for checkpoints saved before it was recorded.
  """
  with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
    return checkpointer.metadata(path).custom_metadata or {}


def _migrated(
    metadata: _Metadata, arrays: _Arrays, path: str
) -> tuple[_Metadata, _Arrays]:
  """Returns a checkpoint's `config` item and arrays at `FORMAT_VERSION`."""
  version = metadata.get('format_version')
  if version not in range(1, FORMAT_VERSION + 1):
    raise ValueError(
        f'The inference checkpoint at {path} has format version {version!r},'
        f' but this code reads versions 1 to {FORMAT_VERSION}: a newer'
        ' version needs newer code.'
    )
  while (old := metadata['format_version']) < FORMAT_VERSION:
    metadata, arrays = _MIGRATIONS[old](metadata, arrays)
    metadata['format_version'] = old + 1
  return metadata, arrays


def _restore(path: str) -> tuple[_Metadata, _Arrays]:
  """Returns the `config` and `arrays` items of the checkpoint at `path`.

  They are migrated to `FORMAT_VERSION`, and arrays are numpy arrays.
  """
  with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
    restored = checkpointer.restore(
        path,
        ocp.args.Composite(**{
            _CONFIG: ocp.args.JsonRestore(),
            _ARRAYS: ocp.args.StandardRestore(),
        }),
    )
  return _migrated(restored[_CONFIG], restored[_ARRAYS], path)


def _model_data(
    metadata: _Metadata, arrays: _Arrays
) -> model_data_lib.ModelData:
  """Returns the model data of a checkpoint from its `config` item and arrays.

  Args:
    metadata: The checkpoint's `config` item.
    arrays: The checkpoint's arrays, nested by name.
  """
  data_structure = metadata[_MODEL_DATA]
  data_arrays = arrays[_MODEL_DATA]
  # orbax does not save empty dicts, such as the arrays of a dataset without
  # variables.
  scale_arrays = data_arrays.get(_SCALES, {})
  return model_data_lib.ModelData(
      surface=_dataset(data_structure[_SURFACE], data_arrays[_SURFACE]),
      scales={
          name: _dataset(structure, scale_arrays.get(name, {}))
          for name, structure in data_structure[_SCALES].items()
      },
  )


def load_model_data(path: str) -> model_data_lib.ModelData:
  """Returns the model data of the inference checkpoint at `path`.

  Values are equal to those saved, but attributes of datasets and variables
  are stored as JSON, which does not keep their types: numpy scalars come back
  as Python numbers, and tuples and numpy arrays as lists.
  """
  return _model_data(*_restore(path))


def load(
    path: str,
    remat: model_lib.Remat,
    mesh: parallelism.Mesh | None = None,
) -> model_lib.Model:
  """Returns the model of the inference checkpoint at `path`.

  Arrays are read in full onto the host and then placed on devices, so this
  supports single-process runs only. Restoring each process's shards of
  arrays sharded over several processes is not implemented.

  Args:
    path: Directory of the checkpoint, see `save`.
    remat: Granularity of rematerialization in a model step, see
      `ModelConfig.remat`. It is chosen for the devices the model runs on, so
      checkpoints do not store it.
    mesh: Mesh the model is built for, which need not be that of the model
      the checkpoint was saved from. Defaults to an unsharded mesh. Constants
      are placed as the model built for it places them.
  """
  metadata, arrays = _restore(path)
  model_data = _model_data(metadata, arrays)
  config = model_config_from_record(metadata, remat)
  # All constants, which may be drawn from this seed, are replaced below.
  model = config.build(
      mesh if mesh is not None else parallelism.Mesh(),
      model_data,
      nnx.Rngs(0),
  )
  _set_constants(model, metadata[_VARIABLES], arrays[_VARIABLES])
  return model
