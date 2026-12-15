"""Inference checkpoints: all that is needed to build a trained `Model`.

An inference checkpoint is a directory holding a model's configuration, the
moving average of its parameters over training, its normalization statistics
and the model data it was built from. `load` builds the model from the
checkpoint alone, without the training configuration or the files the model
data was read from. It does not hold the parameters being optimized or the
optimizer state, so training cannot resume from it: that is what training
checkpoints are for.

The directory is an orbax checkpoint of two items:

- `config`: JSON with `format_version`, the `ModelConfig` as `model`, and the
  dimensions, attributes and types of the variables of the model data as
  `model_data`.
- `arrays`: arrays by name, under `parameters` and `statistics` by the path of
  their variable in the model, and under `model_data` by dataset and variable.

Arrays are read by name, so a checkpoint does not depend on the order in which
a model's variables are traversed.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import dataclasses
from typing import Any

import dacite
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import nnx_adapter
import numpy as np
import orbax.checkpoint as ocp
from terrax.core import parallelism
import xarray

# Version of the layout described in the module docstring. Checkpoints must
# stay loadable: a change to the layout takes a new version, and `load` keeps
# reading the old ones.
FORMAT_VERSION = 1

_CONFIG = 'config'
_ARRAYS = 'arrays'
_PARAMETERS = 'parameters'
_STATISTICS = 'statistics'
_MODEL_DATA = 'model_data'
_SURFACE = 'surface'
_SCALES = 'scales'

# Arrays by name, nested by the parts of the names.
_Arrays = dict[str, Any]


def _json(value: Any) -> Any:
  """Returns `value` as JSON holds it, with numpy values as Python ones."""
  if isinstance(value, Mapping):
    return {str(k): _json(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json(v) for v in value]
  # Attributes of datasets read from netCDF are numpy scalars and arrays.
  if isinstance(value, (np.ndarray, np.generic)):
    return value.tolist()
  return value


def _name_parts(path: tuple[Any, ...]) -> list[str]:
  """Returns the parts of the name of the array at pytree `path` of a state.

  They are the keys of the modules, variables and values the array is in,
  such as `physics_step`, `kernel` or, in a dict of fields, a variable name.

  Args:
    path: Path of a leaf, as `jax.tree_util.tree_leaves_with_path` gives it.
  """
  # jax's path entries hold their key under a name that depends on the kind
  # of container, and have no common accessor.
  return [
      str(getattr(k, 'key', getattr(k, 'idx', getattr(k, 'name', k))))
      for k in path
  ]


def _state_arrays(state: nnx.State) -> _Arrays:
  """Returns the arrays of `state`, nested by the parts of their names."""
  arrays: _Arrays = {}
  leaves = jax.tree_util.tree_leaves_with_path(nnx.as_pure(state))
  for path, value in leaves:
    *parents, last = _name_parts(path)
    entry = arrays
    for part in parents:
      entry = entry.setdefault(part, {})
    entry[last] = np.asarray(value)
  return arrays


def _named(arrays: _Arrays, prefix: str = '') -> Iterator[tuple[str, Any]]:
  """Yields each array of `arrays` with its name, the parts joined by `/`."""
  for key, value in arrays.items():
    # Arrays are nested in dicts, as `_state_arrays` nests them.
    if isinstance(value, dict):
      yield from _named(value, f'{prefix}{key}/')
    else:
      yield f'{prefix}{key}', value


def _update_state(
    model: model_lib.Model, filter_: Any, arrays: _Arrays, kind: str
) -> None:
  """Sets the variables of `model` matching `filter_` from `arrays`.

  Args:
    model: The model, updated in place.
    filter_: nnx filter of the variables to set.
    arrays: Arrays nested by the parts of their names, see `_state_arrays`.
    kind: What the variables are, for error messages.
  """
  state = nnx.as_pure(nnx.state(model, filter_))
  saved = dict(_named(arrays))
  leaves = jax.tree_util.tree_leaves_with_path(state)
  names = ['/'.join(_name_parts(path)) for path, _ in leaves]
  if set(names) != saved.keys():
    raise ValueError(
        f'The {kind} of the checkpoint do not match the model it describes:'
        f' missing {sorted(set(names) - saved.keys())}, unexpected'
        f' {sorted(saved.keys() - set(names))}.'
    )
  for name, (_, value) in zip(names, leaves):
    if saved[name].shape != value.shape:
      raise ValueError(
          f'The checkpoint holds {kind} {name!r} of shape {saved[name].shape},'
          f' but the model it describes has shape {value.shape}.'
      )
  values = [jnp.asarray(saved[name]) for name in names]
  nnx.update(model, jax.tree.unflatten(jax.tree.structure(state), values))


def _dataset_parts(dataset: xarray.Dataset) -> tuple[dict, _Arrays]:
  """Returns the structure of `dataset` as JSON, and its arrays by variable."""
  arrays = {}
  for name, variable in dataset.variables.items():
    if variable.dtype.kind not in 'fiub':
      raise ValueError(
          f'Model data variable {name!r} has type {variable.dtype}; only'
          ' numbers and booleans can be saved.'
      )
    arrays[str(name)] = np.asarray(variable.values)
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


def save(
    path: str,
    config: model_lib.ModelConfig,
    model_data: model_data_lib.ModelData,
    parameters: nnx.State,
    statistics: nnx.State,
) -> None:
  """Saves an inference checkpoint of a model to `path`.

  Arrays are saved unsharded, so the checkpoint loads on any devices.

  Args:
    path: Directory of the checkpoint, which must not exist: a local path, or
      a path such as `gs://bucket/dir` of a file system orbax supports.
    config: Configuration of the model.
    model_data: Data the model was built from.
    parameters: Parameters of the model, as `nnx.state(model, nnx.Param)`
      holds them: of a training state, the moving average `ema_params`.
    statistics: Normalization statistics of the model, as
      `nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)` holds them.
  """
  surface_structure, surface_arrays = _dataset_parts(model_data.surface)
  scales = {k: _dataset_parts(v) for k, v in model_data.scales.items()}
  metadata = {
      'format_version': FORMAT_VERSION,
      'model': dataclasses.asdict(config),
      _MODEL_DATA: {
          _SURFACE: surface_structure,
          _SCALES: {k: structure for k, (structure, _) in scales.items()},
      },
  }
  arrays = {
      _PARAMETERS: _state_arrays(parameters),
      _STATISTICS: _state_arrays(statistics),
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
    )


def _restore(path: str) -> tuple[dict, _Arrays]:
  """Returns the `config` and `arrays` items of the checkpoint at `path`."""
  with ocp.Checkpointer(ocp.CompositeCheckpointHandler()) as checkpointer:
    metadata = checkpointer.restore(
        path, ocp.args.Composite(**{_CONFIG: ocp.args.JsonRestore()})
    )[_CONFIG]
    version = metadata.get('format_version')
    if version != FORMAT_VERSION:
      raise ValueError(
          f'The inference checkpoint at {path} has format version {version!r},'
          f' but this code reads version {FORMAT_VERSION}.'
      )
    arrays = checkpointer.restore(
        path, ocp.args.Composite(**{_ARRAYS: ocp.args.StandardRestore()})
    )[_ARRAYS]
  return metadata, arrays


def _model_data(metadata: dict, arrays: _Arrays) -> model_data_lib.ModelData:
  # Empty groups of arrays, such as the statistics of a model without any,
  # are not saved.
  data_structure = metadata[_MODEL_DATA]
  data_arrays = arrays.get(_MODEL_DATA, {})
  scale_arrays = data_arrays.get(_SCALES, {})
  return model_data_lib.ModelData(
      surface=_dataset(data_structure[_SURFACE], data_arrays[_SURFACE]),
      scales={
          name: _dataset(structure, scale_arrays.get(name, {}))
          for name, structure in data_structure[_SCALES].items()
      },
  )


def load_model_data(path: str) -> model_data_lib.ModelData:
  """Returns the model data of the inference checkpoint at `path`."""
  return _model_data(*_restore(path))


def load(path: str, mesh: parallelism.Mesh | None = None) -> model_lib.Model:
  """Returns the model of the inference checkpoint at `path`.

  Args:
    path: Directory of the checkpoint, see `save`.
    mesh: Mesh the model is built for, which need not be that of the model
      the checkpoint was saved from. Defaults to an unsharded mesh.
  """
  metadata, arrays = _restore(path)
  model_data = _model_data(metadata, arrays)
  config = dacite.from_dict(
      model_lib.ModelConfig,
      metadata['model'],
      config=dacite.Config(strict=True),
  )
  # The initial parameters this seed draws are all replaced below.
  model = config.build(mesh or parallelism.Mesh(), model_data, nnx.Rngs(0))
  _update_state(model, nnx.Param, arrays.get(_PARAMETERS, {}), 'parameters')
  _update_state(
      model,
      nnx_adapter.NORMALIZATION_STATISTICS,
      arrays.get(_STATISTICS, {}),
      'statistics',
  )
  return model
