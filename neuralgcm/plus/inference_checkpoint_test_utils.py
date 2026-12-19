"""Models for tests of inference checkpoints, and golden checkpoints of them.

A golden checkpoint is a small inference checkpoint committed to the
repository, in `testdata/inference_checkpoint_v<version>`, with a digest of
each of its model's constants and the inputs and outputs of a step of its
model, all taken from the model in memory when it was written. Tests load it
with current code, checking that checkpoints of its format version still load
and give the same model: every constant exactly, and a step that runs and
gives the same outputs. Write one for a new format version with

  python -m neuralgcm.plus.inference_checkpoint_test_utils

and keep those of earlier versions. Never rewrite the golden checkpoint of an
existing version: it would then no longer test that old checkpoints load.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from absl import app
import coordax as cx
import dacite
from flax import nnx
import jax
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import test_utils
from neuralgcm.plus import train
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.scripts import make_demo_model_data
import numpy as np
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing

PRESSURE_KEY = 'era5:pressure'
CHECKPOINT = 'checkpoint'
EXPECTED = 'expected.npz'
DIGESTS = 'digests.json'
# Grids of golden checkpoints: coarser than the tiny model's, to keep the
# stored inputs and outputs small.
GOLDEN_GRIDS = {
    'model': {'truncation': 15},
    'levels': {'n_levels': 8},
    'dycore': {'truncation': 14},
}
# Keys of `EXPECTED` are `<group>/<variable>`; the groups are the prognostics
# and forcings a step starts from, and the prognostics and observations after.
_INPUTS = 'inputs'
_FORCINGS = 'forcings'
_PROGNOSTICS = 'prognostics'
_OBSERVATIONS = 'observations'
_OUTPUTS = (_PROGNOSTICS, _OBSERVATIONS)
# Hours of forcings stored: those a step reads, which start with the step.
_FORCING_HOURS = 2

# Constants other than parameters and normalization statistics, which are
# otherwise built from the config and model data.
_OTHER_CONSTANTS = nnx.All(
    nnx.Not(nnx.Param), nnx.Not(train.NORMALIZATION_STATISTICS)
)


def golden_dir(version: int) -> str:
  """Returns the directory of the golden checkpoint of format `version`."""
  return os.path.join(
      os.path.dirname(__file__), 'testdata', f'inference_checkpoint_v{version}'
  )


def config(
    grids: dict[str, Any] | None = None, **network_config
) -> model_lib.ModelConfig:
  """Returns the tiny model's config, with other grids or network sizes.

  Args:
    grids: Grids config. Defaults to the tiny model's.
    **network_config: Values of the config of the learned physics network to
      replace, such as `hidden_size`.
  """
  values = training_test_utils.tiny_model_config()
  if grids is not None:
    values['grids'] = grids
  network = training_test_utils.TINY_NETWORK
  values['learned_physics']['network'] = network | {
      'config': network['config'] | network_config
  }
  return dacite.from_dict(
      model_lib.ModelConfig, values, config=dacite.Config(strict=True)
  )


def model_data(
    model_config: model_lib.ModelConfig,
) -> model_data_lib.ModelData:
  """Returns synthetic model data on the grid of `model_config`."""
  grid = grids(model_config).model.lon_lat_grid
  return test_utils.model_data(grid, make_demo_model_data.scale_tables())


# Change of constants other than parameters and statistics. Some of them are
# tiny, such as scales of tendencies (1e-11 and up), and some are zero, such
# as shifts of tendencies, so an absolute change must be tiny too: 0.01 makes
# a step's outputs overflow.
_RELATIVE_CHANGE = 1.01
_ABSOLUTE_CHANGE = 1e-12


def _scaled(value):
  """Returns a variable's value, an array, field or dict of them, changed."""
  # Values of variables are untyped; `jax.tree.map` would not scale the numpy
  # data of fields, which are not leaves.
  if isinstance(value, dict):
    return {k: _scaled(v) for k, v in value.items()}
  if isinstance(value, cx.Field):
    data: Any = value.data  # A numpy or jax array.
    changed = data * _RELATIVE_CHANGE + _ABSOLUTE_CHANGE
    return cx.Field(changed, value.dims, value.axes)
  return value * _RELATIVE_CHANGE + _ABSOLUTE_CHANGE


def trained_model(
    mesh: parallelism.Mesh | None = None,
    model_config: model_lib.ModelConfig | None = None,
) -> tuple[model_lib.Model, nnx.State]:
  """Returns a model with trained constants, and its parameters' average.

  Every constant differs from that of the model `inference_checkpoint.load`
  builds from the config before setting constants: parameters are drawn from
  another seed (and stand for the parameters being optimized, from which their
  moving average differs in every array), normalization statistics are
  random, and other constants are changed by about 1% (by 1e-12 if zero),
  which keeps a step's outputs finite and of the size of its inputs.

  Args:
    mesh: Mesh the model is built for. Defaults to an unsharded mesh.
    model_config: Config of the model. Defaults to `config()`.

  Returns:
    The model, and the moving average of its parameters.
  """
  model_config = model_config or config()
  model = model_config.build(
      mesh or parallelism.Mesh(), model_data(model_config), nnx.Rngs(7)
  )
  demo_test_utils.randomize_statistics(model, seed=3)
  for _, variable in nnx.to_flat_state(nnx.state(model, _OTHER_CONSTANTS)):
    variable.set_value(_scaled(variable.get_value()))
  average = jax.tree.map(lambda x: 0.5 * x + 0.01, nnx.state(model, nnx.Param))
  return model, average


def grids(model_config: model_lib.ModelConfig) -> grids_lib.ModelGrids:
  """Returns the grids of a model of `model_config`, unsharded."""
  return model_config.grids.build(parallelism.Mesh())


def golden_grids() -> grids_lib.ModelGrids:
  """Returns the grids of golden checkpoints' models."""
  return dacite.from_dict(
      grids_lib.GridsConfig, GOLDEN_GRIDS, config=dacite.Config(strict=True)
  ).build(parallelism.Mesh())


def inputs(model_grids: grids_lib.ModelGrids):
  """Returns prognostics and forcings for a step of a model on `model_grids`."""
  prognostics = demo_test_utils.prognostics(0, model_grids)
  forcings = demo_test_utils.forcings(
      _FORCING_HOURS, model_grids.model.lon_lat_grid
  )
  return prognostics, forcings


def step_and_observe(
    model: model_lib.Model,
    model_grids: grids_lib.ModelGrids,
    prognostics,
    forcings,
):
  """Returns the prognostics after a step of `model`, and observations."""
  grid = model_grids.model.lon_lat_grid
  model_inputs = {'nondim_atmosphere_prognostics': prognostics}
  state = model.initial_state(
      model_inputs, forcings, cx.field(jax.random.key(0))
  )
  state = model.step(state, forcings)
  levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
  queries: typing.Queries = {
      PRESSURE_KEY: {'temperature': cx.coords.compose(levels, grid)},
  }
  return state.prognostics, model.observe(state, queries, forcings)


def _arrays(group: str, fields: dict[str, cx.Field]) -> dict[str, np.ndarray]:
  """Returns the data of `fields` other than times, keyed for `EXPECTED`."""
  return {
      f'{group}/{k}': np.asarray(v.data)
      for k, v in fields.items()
      if k != 'time'
  }


def _with_data(template: dict[str, cx.Field], stored, group: str):
  """Returns `template` with its data other than times from `stored`."""
  return {
      k: v if k == 'time' else cx.Field(stored[f'{group}/{k}'], v.dims, v.axes)
      for k, v in template.items()
  }


def expected_inputs(directory: str):
  """Returns the prognostics and forcings a golden checkpoint's step reads.

  Values are those stored; coordinates and times are those of `inputs` on
  `golden_grids()`.
  """
  return _stored_inputs(np.load(os.path.join(directory, EXPECTED)))


def _stored_inputs(stored):
  """Returns the prognostics and forcings with values from `stored`."""
  prognostics, forcings = inputs(golden_grids())
  ocean_key = demo_test_utils.OCEAN_KEY
  return _with_data(prognostics, stored, _INPUTS), {
      ocean_key: _with_data(forcings[ocean_key], stored, _FORCINGS)
  }


def expected_outputs(directory: str) -> dict[str, np.ndarray]:
  """Returns the stored outputs of a golden checkpoint's step, by key."""
  stored = np.load(os.path.join(directory, EXPECTED))
  return {k: stored[k] for k in stored.files if k.split('/')[0] in _OUTPUTS}


def outputs(model: model_lib.Model, prognostics, forcings):
  """Returns outputs of a step of a golden checkpoint's `model`.

  They are keyed as `expected_outputs` keys them. The step samples a random
  field, whose values depend on jax's global `jax_threefry_partitionable`
  flag, so the step runs with it set to its default since jax 0.5, with which
  golden outputs are written, whatever it is set to elsewhere.
  """
  with jax.threefry_partitionable(True):
    stepped, observations = step_and_observe(
        model, golden_grids(), prognostics, forcings
    )
  return _arrays(_PROGNOSTICS, stepped) | _arrays(
      _OBSERVATIONS, observations[PRESSURE_KEY]
  )


def digests(model: model_lib.Model) -> dict[str, dict[str, Any]]:
  """Returns the shape, dtype and sha256 of each constant of `model`.

  Keys are the variable paths joined by `/`, with the key of each entry of a
  dict-valued variable; a field's digest is that of its data.
  """
  result = {}
  for path, variable in nnx.to_flat_state(nnx.state(model)):
    value = variable.get_value()
    # Values are arrays, fields or dicts of them.
    entries = value.items() if isinstance(value, dict) else [(None, value)]
    for key, entry in entries:
      data = np.asarray(entry.data if isinstance(entry, cx.Field) else entry)
      name = '/'.join(
          [str(p) for p in path] + ([key] if key is not None else [])
      )
      result[name] = {
          'shape': list(data.shape),
          'dtype': str(data.dtype),
          'sha256': (
              hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()
          ),
      }
  return result


def expected_digests(directory: str) -> dict[str, dict[str, Any]]:
  """Returns the digests of a golden checkpoint's constants."""
  with open(os.path.join(directory, DIGESTS)) as f:
    return json.load(f)


def write_golden(directory: str) -> None:
  """Writes a golden checkpoint, digests of its constants, and a step.

  Raises:
    ValueError: If the step's outputs are not all finite, so that comparing
      them would check little.
  """
  os.makedirs(directory)
  model_config = config(GOLDEN_GRIDS)
  model, average = trained_model(model_config=model_config)
  nnx.update(model, average)
  inference_checkpoint.save(
      os.path.join(directory, CHECKPOINT),
      model_config,
      model_data(model_config),
      model,
      average,
      custom_metadata={},
  )
  # orbax writes these markers holding the absolute path written to, which
  # should not be committed; it does not read them when restoring local paths.
  for root, _, files in os.walk(directory):
    if 'commit_success.txt' in files:
      os.remove(os.path.join(root, 'commit_success.txt'))
  with open(os.path.join(directory, DIGESTS), 'w') as f:
    json.dump(digests(model), f, indent=1, sort_keys=True)
    f.write('\n')
  prognostics, forcings = inputs(golden_grids())
  stored = _arrays(_INPUTS, prognostics) | _arrays(
      _FORCINGS, forcings[demo_test_utils.OCEAN_KEY]
  )
  # Stored as float32, which the model computes in, and outputs are computed
  # from the values as stored.
  stored = {k: v.astype(np.float32) for k, v in stored.items()}
  step_outputs = outputs(model, *_stored_inputs(stored))
  if bad := [k for k, v in step_outputs.items() if not np.isfinite(v).all()]:
    raise ValueError(f'Outputs {bad} of the golden step are not all finite.')
  path = os.path.join(directory, EXPECTED)
  # numpy's stubs let unpacked arrays match its `allow_pickle` argument.
  arrays = stored | step_outputs
  np.savez_compressed(path, **arrays)  # pyrefly: ignore[bad-argument-type]


def main(argv):
  del argv  # Unused.
  write_golden(golden_dir(inference_checkpoint.FORMAT_VERSION))


if __name__ == '__main__':
  jax.config.update('jax_platforms', 'cpu')
  app.run(main)
