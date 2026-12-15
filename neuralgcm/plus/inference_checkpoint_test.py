"""Tests of inference checkpoints."""

import json
import os

from absl.testing import absltest
import coordax as cx
import dacite
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import demo_test_utils
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import train
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.scripts import make_demo_model_data
import numpy as np
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import typing
import xarray

_PRESSURE_KEY = 'era5:pressure'


def _config(hidden_size: int | None = None) -> model_lib.ModelConfig:
  """Returns the tiny model's config, or one with other network sizes."""
  values = training_test_utils.tiny_model_config()
  if hidden_size is not None:
    network = training_test_utils.TINY_NETWORK
    values['learned_physics']['network'] = network | {
        'config': network['config'] | {'hidden_size': hidden_size}
    }
  return dacite.from_dict(
      model_lib.ModelConfig, values, config=dacite.Config(strict=True)
  )


def _trained_model(mesh: parallelism.Mesh | None = None):
  """Returns a model, and the states an inference checkpoint of it holds.

  The model's initial parameters are drawn from another seed than the one
  `inference_checkpoint.load` builds with, and stand for the parameters being
  optimized. The moving average differs from them in every array, and the
  statistics from their initial values.

  Args:
    mesh: Mesh the model is built for. Defaults to an unsharded mesh.

  Returns:
    The model, the moving average of its parameters, and its statistics.
  """
  model = _config().build(
      mesh or parallelism.Mesh(), demo_test_utils.model_data(), nnx.Rngs(7)
  )
  demo_test_utils.randomize_statistics(model, seed=3)
  statistics = nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)
  average = jax.tree.map(
      lambda x: 0.5 * x + 0.01, nnx.as_pure(nnx.state(model, nnx.Param))
  )
  return model, average, statistics


def _save(path: str, mesh: parallelism.Mesh | None = None) -> model_lib.Model:
  """Saves a checkpoint of `_trained_model`, returning the model it describes.

  The returned model holds the moving average of parameters, as the model
  loaded from the checkpoint should.
  """
  model, average, statistics = _trained_model(mesh)
  inference_checkpoint.save(
      path, _config(), demo_test_utils.model_data(), average, statistics
  )
  nnx.update(model, average)
  return model


def _step_and_observe(model: model_lib.Model):
  """Returns the prognostics after a step of `model`, and observations."""
  grid = demo_test_utils.grids().model.lon_lat_grid
  forcings = demo_test_utils.forcings()
  inputs = {'nondim_atmosphere_prognostics': demo_test_utils.prognostics(0)}
  state = model.initial_state(inputs, forcings, cx.field(jax.random.key(0)))
  state = model.step(state, forcings)
  levels = coordinates.PressureLevels(demo_test_utils.PRESSURE_LEVELS)
  queries: typing.Queries = {
      _PRESSURE_KEY: {'temperature': cx.coords.compose(levels, grid)},
  }
  return state.prognostics, model.observe(state, queries, forcings)


def _arrays(tree) -> list[np.ndarray]:
  # Times are structs of arrays, and random keys have no numpy dtype.
  return [
      np.asarray(
          jax.random.key_data(x)
          if jnp.issubdtype(x.dtype, jax.dtypes.prng_key)
          else x
      )
      for x in jax.tree.leaves(tree)
  ]


class InferenceCheckpointTest(absltest.TestCase):

  def _path(self) -> str:
    return os.path.join(self.create_tempdir().full_path, 'checkpoint')

  def assert_outputs_equal(self, actual, expected):
    """Asserts that outputs of `_step_and_observe` are bitwise equal."""
    actual_arrays, expected_arrays = _arrays(actual), _arrays(expected)
    self.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
    for a, b in zip(actual_arrays, expected_arrays, strict=True):
      np.testing.assert_array_equal(a, b)

  def test_loaded_model_steps_and_observes_like_the_saved_one(self):
    path = self._path()
    model = _save(path)
    loaded = inference_checkpoint.load(path)
    # The same arrays, computation and device give the same bits.
    self.assert_outputs_equal(
        _step_and_observe(loaded), _step_and_observe(model)
    )

  def test_loads_the_moving_average_of_parameters(self):
    path = self._path()
    raw, average, _ = _trained_model()
    _save(path)
    loaded = nnx.as_pure(nnx.state(inference_checkpoint.load(path), nnx.Param))
    raw_leaves = jax.tree.leaves(nnx.as_pure(nnx.state(raw, nnx.Param)))
    self.assertEqual(jax.tree.structure(loaded), jax.tree.structure(average))
    for actual, expected, unexpected in zip(
        jax.tree.leaves(loaded), jax.tree.leaves(average), raw_leaves
    ):
      np.testing.assert_array_equal(actual, expected)
      self.assertFalse(np.array_equal(actual, unexpected))

  def test_loads_the_statistics(self):
    path = self._path()
    _, _, statistics = _trained_model()
    _save(path)
    loaded = nnx.state(
        inference_checkpoint.load(path), nnx_adapter.NORMALIZATION_STATISTICS
    )
    expected = jax.tree.leaves(nnx.as_pure(statistics))
    actual = jax.tree.leaves(nnx.as_pure(loaded))
    self.assertNotEmpty(expected)
    for a, b in zip(actual, expected, strict=True):
      np.testing.assert_array_equal(a, b)

  def test_loads_the_model_data(self):
    path = self._path()
    _save(path)
    loaded = inference_checkpoint.load_model_data(path)
    expected = demo_test_utils.model_data()
    xarray.testing.assert_identical(loaded.surface, expected.surface)
    self.assertEqual(loaded.scales.keys(), expected.scales.keys())
    for name, table in expected.scales.items():
      with self.subTest(name):
        xarray.testing.assert_identical(loaded.scales[name], table)
        for key in table.data_vars:
          self.assertEqual(loaded.scales[name][key].dtype, table[key].dtype)

  def test_loads_model_data_read_from_files(self):
    # Model data read from netCDF files, as training reads it, has
    # attributes that are numpy values.
    data_dir = self.create_tempdir().full_path
    written = demo_test_utils.model_data()
    make_demo_model_data.write(data_dir, written.surface, written.scales)
    expected = model_data_lib.ModelDataConfig(
        surface_path=os.path.join(data_dir, make_demo_model_data.SURFACE_FILE),
        scales={k: os.path.join(data_dir, f'{k}.nc') for k in written.scales},
    ).load()
    path = self._path()
    _, average, statistics = _trained_model()
    inference_checkpoint.save(path, _config(), expected, average, statistics)
    loaded = inference_checkpoint.load_model_data(path)
    xarray.testing.assert_equal(loaded.surface, expected.surface)
    for name, table in expected.scales.items():
      with self.subTest(name):
        xarray.testing.assert_equal(loaded.scales[name], table)
    # The model is built from the loaded data, which must pass its checks.
    inference_checkpoint.load(path)

  def test_model_saved_from_a_sharded_mesh_loads_on_the_default_mesh(self):
    path = self._path()
    mesh = train.Parallelism().build(ensemble_size=2)
    model = _save(path, mesh)
    self.assertIsNotNone(model.mesh.spmd_mesh)
    loaded = inference_checkpoint.load(path)
    self.assertEqual(loaded.mesh, parallelism.Mesh())
    unsharded = _save(self._path())
    self.assert_outputs_equal(
        _step_and_observe(loaded), _step_and_observe(unsharded)
    )

  def test_unknown_format_version_raises(self):
    path = self._path()
    _save(path)
    metadata_path = os.path.join(path, 'config', 'metadata')
    with open(metadata_path) as f:
      metadata = json.load(f)
    self.assertEqual(metadata['format_version'], 1)
    metadata['format_version'] = 2
    with open(metadata_path, 'w') as f:
      json.dump(metadata, f)
    with self.assertRaisesRegex(ValueError, 'format version 2'):
      inference_checkpoint.load(path)

  def test_parameters_that_do_not_match_the_config_raise(self):
    path = self._path()
    _, average, statistics = _trained_model()
    config = _config(hidden_size=4)
    inference_checkpoint.save(
        path, config, demo_test_utils.model_data(), average, statistics
    )
    with self.assertRaisesRegex(ValueError, 'shape'):
      inference_checkpoint.load(path)


if __name__ == '__main__':
  absltest.main()
