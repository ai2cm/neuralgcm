"""Tests of inference checkpoints."""

import dataclasses
import json
import os
from unittest import mock

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import inference_checkpoint_test_utils as test_utils
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import model_data as model_data_lib
from neuralgcm.plus import train
from neuralgcm.plus import training_test_utils
from neuralgcm.plus.scripts import make_demo_model_data
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
import pytest
from terrax.core import parallelism
from terrax.training import data_loading
import xarray


def _model_data() -> model_data_lib.ModelData:
  """Returns the model data of the tiny model of `test_utils.config()`."""
  return test_utils.model_data(test_utils.config())


def _save(
    path: str,
    mesh: parallelism.Mesh | None = None,
    config: model_lib.ModelConfig | None = None,
) -> model_lib.Model:
  """Saves a checkpoint of `trained_model`, returning the model it describes.

  The returned model holds the moving average of parameters, as the model
  loaded from the checkpoint should.

  Args:
    path: Directory of the checkpoint.
    mesh: Mesh the model is built for. Defaults to an unsharded mesh.
    config: Config saved with the model. Defaults to that of the model.
  """
  model, average = test_utils.trained_model(mesh)
  nnx.update(model, average)
  inference_checkpoint.save(
      path,
      config or test_utils.config(),
      _model_data(),
      model,
      average,
      custom_metadata={},
  )
  return model


def _step_and_observe(model: model_lib.Model):
  model_grids = test_utils.grids(test_utils.config())
  return test_utils.step_and_observe(
      model, model_grids, *test_utils.inputs(model_grids)
  )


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


def _constants(model: model_lib.Model) -> list:
  """Returns the arrays of the constants of `model`, in traversal order."""
  return jax.tree.leaves(nnx.state(model))


def _edit_config_item(path: str, edit) -> None:
  """Applies `edit` to the JSON `config` item of the checkpoint at `path`."""
  metadata_path = os.path.join(path, 'config', 'metadata')
  with open(metadata_path) as f:
    metadata = json.load(f)
  edit(metadata)
  with open(metadata_path, 'w') as f:
    json.dump(metadata, f)


class InferenceCheckpointTest(absltest.TestCase):

  def _path(self) -> str:
    return os.path.join(self.create_tempdir().full_path, 'checkpoint')

  def assert_outputs_equal(self, actual, expected):
    """Asserts that step outputs are finite and bitwise equal."""
    actual_arrays, expected_arrays = _arrays(actual), _arrays(expected)
    self.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
    for a, b in zip(actual_arrays, expected_arrays, strict=True):
      # `assert_array_equal` takes NaNs as equal, so two models that both
      # gave NaN would otherwise compare equal.
      self.assertTrue(np.isfinite(a).all())
      np.testing.assert_array_equal(a, b)

  def assert_constants_equal(self, actual, expected):
    """Asserts that constants of two models are equal and of equal dtypes."""
    pairs = zip(_constants(actual), _constants(expected), strict=True)
    for a, b in pairs:
      self.assertEqual(a.dtype, b.dtype)
      np.testing.assert_array_equal(a, b)

  def assert_placed_as_built(self, loaded, mesh: parallelism.Mesh):
    """Asserts that constants are placed as in a model built for `mesh`.

    Numpy constants stay numpy, and jax ones have the sharding the model
    built for `mesh` gives them.
    """
    built = test_utils.config().build(mesh, _model_data(), nnx.Rngs(0))
    pairs = zip(_constants(loaded), _constants(built), strict=True)
    for a, b in pairs:
      self.assertEqual(type(a), type(b))
      self.assertEqual(
          getattr(a, 'sharding', None), getattr(b, 'sharding', None)
      )

  def test_loaded_model_steps_and_observes_like_the_saved_one(self):
    path = self._path()
    model = _save(path)
    loaded = inference_checkpoint.load(path, 'none')
    # The same arrays, computation and device give the same bits.
    self.assert_outputs_equal(
        _step_and_observe(loaded), _step_and_observe(model)
    )

  def test_loads_every_constant(self):
    path = self._path()
    model = _save(path)
    loaded = inference_checkpoint.load(path, 'none')
    self.assert_constants_equal(loaded, model)
    self.assert_placed_as_built(loaded, parallelism.Mesh())
    # None of them is what building the model gives, as for constants drawn
    # from the random number generator `load` builds with.
    built = test_utils.config().build(
        parallelism.Mesh(), _model_data(), nnx.Rngs(0)
    )
    pairs = zip(_constants(loaded), _constants(built), strict=True)
    for a, b in pairs:
      self.assertFalse(np.array_equal(a, b))

  def test_loads_constants_of_the_types_jax_computes_with(self):
    # Calibration sets constants from a jitted computation, which turns
    # float64 numpy constants of a built model into float32 jax ones.
    path = self._path()
    model, average = test_utils.trained_model()
    nnx.update(model, average)
    built_dtypes = [a.dtype for a in _constants(model)]
    constants = nnx.state(model)
    nnx.update(model, jax.jit(lambda state: state)(constants))
    self.assertNotEqual([a.dtype for a in _constants(model)], built_dtypes)
    inference_checkpoint.save(
        path,
        test_utils.config(),
        _model_data(),
        model,
        average,
        custom_metadata={},
    )
    loaded = inference_checkpoint.load(path, 'none')
    self.assert_constants_equal(loaded, model)

  def test_saves_the_parameters_given(self):
    path = self._path()
    raw, average = test_utils.trained_model()
    inference_checkpoint.save(
        path,
        test_utils.config(),
        _model_data(),
        raw,
        average,
        custom_metadata={},
    )
    loaded = nnx.state(inference_checkpoint.load(path, 'none'), nnx.Param)
    for a, b in zip(
        jax.tree.leaves(loaded), jax.tree.leaves(average), strict=True
    ):
      np.testing.assert_array_equal(a, b)

  def test_reads_the_custom_metadata_saved(self):
    path = self._path()
    raw, average = test_utils.trained_model()
    metadata = {'step': 3, 'git_commit': 'abc'}
    inference_checkpoint.save(
        path,
        test_utils.config(),
        _model_data(),
        raw,
        average,
        custom_metadata=metadata,
    )
    self.assertEqual(inference_checkpoint.custom_metadata(path), metadata)

  def test_loads_with_the_remat_given(self):
    path = self._path()
    saved_config = dataclasses.replace(test_utils.config(), remat='timestep')
    _save(path, config=saved_config)
    loaded = inference_checkpoint.load(path, 'atmosphere_step')
    self.assertEqual(loaded.remat, 'atmosphere_step')

  def test_parameters_not_of_the_model_raise(self):
    model, average = test_utils.trained_model()
    flat = list(nnx.to_flat_state(average))[1:]
    with self.assertRaisesRegex(ValueError, 'missing'):
      inference_checkpoint.save(
          self._path(),
          test_utils.config(),
          _model_data(),
          model,
          nnx.from_flat_state(flat),
          custom_metadata={},
      )

  def test_loads_the_model_data(self):
    path = self._path()
    _save(path)
    loaded = inference_checkpoint.load_model_data(path)
    expected = _model_data()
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
    written = _model_data()
    make_demo_model_data.write(data_dir, written.surface, written.scales)
    expected = model_data_lib.ModelDataConfig(
        surface_path=os.path.join(data_dir, make_demo_model_data.SURFACE_FILE),
        scales={k: os.path.join(data_dir, f'{k}.nc') for k in written.scales},
    ).load()
    path = self._path()
    model, average = test_utils.trained_model()
    inference_checkpoint.save(
        path, test_utils.config(), expected, model, average, custom_metadata={}
    )
    loaded = inference_checkpoint.load_model_data(path)
    xarray.testing.assert_identical(loaded.surface, expected.surface)
    for name, table in expected.scales.items():
      with self.subTest(name):
        xarray.testing.assert_identical(loaded.scales[name], table)
    # The model is built from the loaded data, which must pass its checks.
    inference_checkpoint.load(path, 'none')

  def test_model_data_variable_names_with_a_slash_raise(self):
    model, average = test_utils.trained_model()
    data = _model_data()
    surface = data.surface.rename({'land_sea_mask': 'land/sea_mask'})
    with self.assertRaisesRegex(ValueError, 'contain "/"'):
      inference_checkpoint.save(
          self._path(),
          test_utils.config(),
          model_data_lib.ModelData(surface=surface, scales=data.scales),
          model,
          average,
          custom_metadata={},
      )

  def test_colliding_names_raise(self):
    with self.assertRaisesRegex(ValueError, 'collide'):
      inference_checkpoint._nested({'a/b': 1, 'a/b/c': 2})
    with self.assertRaisesRegex(ValueError, 'collide'):
      inference_checkpoint._nested({'a/b/c': 1, 'a/b': 2})

  def test_keys_that_name_arrays_ambiguously_raise(self):
    array = np.zeros(2)
    with self.subTest('not a string'):
      # 1 and '1' would both give the name 'v/1'.
      with self.assertRaisesRegex(ValueError, 'not strings'):
        inference_checkpoint._entries({1: array}, ('v',))
    with self.subTest('empty'):
      with self.assertRaisesRegex(ValueError, 'empty'):
        inference_checkpoint._entries({'': array}, ('v',))

  def test_model_saved_from_a_sharded_mesh_loads_on_the_default_mesh(self):
    path = self._path()
    mesh = train.Parallelism().build(ensemble_size=2)
    model = _save(path, mesh)
    self.assertIsNotNone(model.mesh.spmd_mesh)
    loaded = inference_checkpoint.load(path, 'none')
    self.assertEqual(loaded.mesh, parallelism.Mesh())
    unsharded = _save(self._path())
    self.assert_outputs_equal(
        _step_and_observe(loaded), _step_and_observe(unsharded)
    )

  def test_loads_onto_a_sharded_mesh_as_built_for_it(self):
    path = self._path()
    model = _save(path)
    mesh = train.Parallelism().build(ensemble_size=2)
    loaded = inference_checkpoint.load(path, 'none', mesh)
    self.assertEqual(loaded.mesh, mesh)
    self.assert_constants_equal(loaded, model)
    self.assert_placed_as_built(loaded, mesh)

  def test_unknown_format_version_raises(self):
    path = self._path()
    _save(path)

    def newer(metadata):
      self.assertEqual(metadata['format_version'], 1)
      metadata['format_version'] = 2

    _edit_config_item(path, newer)
    with self.assertRaisesRegex(ValueError, 'format version 2'):
      inference_checkpoint.load(path, 'none')

  def test_migrations_apply_before_the_config_is_read(self):
    # A checkpoint written before a field of `ModelConfig` was renamed, as a
    # version 1 checkpoint is to code of a version 2 that renamed `tracers`.
    path = self._path()
    model = _save(path)

    def old_schema(metadata):
      metadata['model']['old_tracers'] = metadata['model'].pop('tracers')

    _edit_config_item(path, old_schema)
    with self.assertRaisesRegex(Exception, 'old_tracers'):
      inference_checkpoint.load(path, 'none')

    def migration(metadata, arrays):
      self.assertEqual(metadata['format_version'], 1)
      metadata['model']['tracers'] = metadata['model'].pop('old_tracers')
      return metadata, arrays

    with (
        mock.patch.object(inference_checkpoint, 'FORMAT_VERSION', 2),
        mock.patch.object(inference_checkpoint, '_MIGRATIONS', {1: migration}),
    ):
      loaded = inference_checkpoint.load(path, 'none')
    self.assert_constants_equal(loaded, model)

  def test_parameters_of_another_shape_raise(self):
    path = self._path()
    _save(path, config=test_utils.config(hidden_size=4))
    with self.assertRaisesRegex(ValueError, 'shape'):
      inference_checkpoint.load(path, 'none')

  def test_variables_missing_from_the_checkpoint_raise(self):
    path = self._path()
    _save(path, config=test_utils.config(num_process_blocks=2))
    with self.assertRaisesRegex(ValueError, r'missing \[.+\], unexpected \[\]'):
      inference_checkpoint.load(path, 'none')

  def test_parameters_of_another_type_raise(self):
    path = self._path()
    model, average = test_utils.trained_model()
    average = jax.tree.map(lambda x: x.astype(jnp.float16), average)
    nnx.update(model, average)
    inference_checkpoint.save(
        path,
        test_utils.config(),
        _model_data(),
        model,
        average,
        custom_metadata={},
    )
    with self.assertRaisesRegex(ValueError, 'type float16'):
      inference_checkpoint.load(path, 'none')

  @pytest.mark.slow
  def test_loads_a_model_calibrated_as_training_calibrates(self):
    model_config = test_utils.config()
    model = model_config.build(parallelism.Mesh(), _model_data(), nnx.Rngs(0))
    datasets = training_test_utils.training_data()
    calibration = train.CalibrationConfig(
        time_slice=train.TimeSlice('2020-01-01T00', '2020-01-01T11'),
        batch_count=1,
    )
    calibration.calibrate(
        model,
        data_loading.DataLoader(datasets),
        datasets,
        {'era5:pressure': list(demo.CORE_PRESSURE_VARS)},
        training_test_utils.ROLLOUT,
        np.timedelta64(1, 'h'),
    )
    path = self._path()
    inference_checkpoint.save(
        path,
        model_config,
        _model_data(),
        model,
        nnx.state(model, nnx.Param),
        custom_metadata={},
    )
    loaded = inference_checkpoint.load(path, 'none')
    self.assert_constants_equal(loaded, model)


class GoldenCheckpointTest(absltest.TestCase):
  """Checkpoints of earlier code load and give the model they gave then."""

  def test_golden_checkpoints_have_no_custom_metadata(self):
    # They were saved before custom metadata was recorded.
    for version in range(1, inference_checkpoint.FORMAT_VERSION + 1):
      with self.subTest(version=version):
        path = os.path.join(
            test_utils.golden_dir(version), test_utils.CHECKPOINT
        )
        self.assertEqual(inference_checkpoint.custom_metadata(path), {})

  def test_loads_golden_checkpoints(self):
    for version in range(1, inference_checkpoint.FORMAT_VERSION + 1):
      with self.subTest(version=version):
        directory = test_utils.golden_dir(version)
        model = inference_checkpoint.load(
            os.path.join(directory, test_utils.CHECKPOINT), 'none'
        )
        # Every constant is exactly that of the model the checkpoint was
        # written from, whether or not a step's outputs depend on it.
        self.assertEqual(
            test_utils.digests(model), test_utils.expected_digests(directory)
        )
        # The rebuilt model also runs and gives the outputs it gave then.
        actual = test_utils.outputs(
            model, *test_utils.expected_inputs(directory)
        )
        expected = test_utils.expected_outputs(directory)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
          self.assertTrue(np.isfinite(value).all(), msg=key)
          self.assertTrue(np.isfinite(actual[key]).all(), msg=key)
          # The tolerance is an allowance, not a derived bound: other versions
          # of jax and XLA, or other CPUs, may order float32 operations
          # differently, changing each result by a few units in the last
          # place, relative 1e-7, and 1e-4 allows that to grow a thousandfold
          # over a step of outputs of the size of its inputs. Constants are
          # checked exactly above.
          scale = np.max(np.abs(value))
          np.testing.assert_allclose(
              actual[key], value, rtol=1e-4, atol=1e-4 * scale, err_msg=key
          )


if __name__ == '__main__':
  absltest.main()
