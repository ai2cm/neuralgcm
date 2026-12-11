"""Equivalence tests of `SpectralDycore` against the reference hybrid model."""

from absl.testing import absltest
from absl.testing import parameterized
import coordax as cx
from flax import nnx
import jax
import jax_datetime as jdt
import numpy as np
from neuralgcm.hybrid import atmosphere as hybrid_atmosphere
from neuralgcm.plus import dycore
from neuralgcm.plus import orography
from neuralgcm.plus import test_utils
from neuralgcm.plus import timesteps
from terrax.core import spatial_filters
from terrax.core import orographies as terrax_orographies
from terrax.core import step_filters
from terrax.core import time_integrators
from terrax.core import transforms


class _FixedTendencies(transforms.TransformABC):
  """Learned physics stand-in that returns fixed tendencies."""

  def __init__(self, tendencies: dict[str, cx.Field]):
    self.tendencies = nnx.data(tendencies)

  def __call__(self, inputs: dict[str, cx.Field]) -> dict[str, cx.Field]:
    del inputs
    return dict(self.tendencies)


# Filters and step settings of the demo configuration in
# neuralgcm/training/ngcm_2_0/demo_hybrid_atmosphere_config.py.
_DYCORE_CONFIG = dycore.DycoreConfig(
    filters=[
        dycore.ModalFilterConfig(
            timescale='1.33333 minutes', order=10, cutoff=0.4
        ),
        dycore.ModalFilterConfig(timescale='40 minutes', order=3, cutoff=0.0),
    ],
    conserve_global_mean=['log_surface_pressure'],
)
_TIMESTEPS_CONFIG = timesteps.TimestepsConfig(timestep='1h', dycore_substeps=3)


def _reference_modal_filter(ylm_map):
  """The demo configuration's dycore filter, written as it is there."""
  dycore_dt = np.timedelta64(1200, 's')
  smooth_filter = spatial_filters.ExponentialModalFilter.from_timescale(
      ylm_map=ylm_map,
      dt=dycore_dt,
      timescale='40 minutes',
      order=3,
      cutoff=0.0,
      sim_units=test_utils.SIM_UNITS,
  )
  sharp_filter = spatial_filters.ExponentialModalFilter.from_timescale(
      ylm_map=ylm_map,
      dt=dycore_dt,
      timescale='1.33333 minutes',
      order=10,
      cutoff=0.4,
      sim_units=test_utils.SIM_UNITS,
  )
  return spatial_filters.SequentialModalFilter(
      [sharp_filter, smooth_filter], ylm_map=ylm_map
  )


def _build_orographies(grids):
  built = orography.OrographyConfig(correction_scale=63.71).build(
      grids,
      test_utils.orography_dataset(grids.model.lon_lat_grid),
      test_utils.SIM_UNITS,
      nnx.Rngs(0),
  )
  # Non-zero learned corrections, as after training.
  unique_modules = {id(m): m for m in (built.model, built.dycore)}.values()
  for i, module in enumerate(unique_modules):
    assert isinstance(module, terrax_orographies.ModalOrographyWithCorrection)
    shape = module.correction.get_value().shape
    module.correction.set_value(
        1e-3 * jax.random.normal(jax.random.key(i + 1), shape)
    )
  return built


def _build_dycore(grids, orography_module, config=_DYCORE_CONFIG):
  return config.build(
      grids,
      _TIMESTEPS_CONFIG.build(),
      orography_module,
      test_utils.SIM_UNITS,
      test_utils.TRACER_NAMES,
  )


def _reference_model(grids, orographies, tendencies):
  separate = grids.has_separate_dycore_grid
  return hybrid_atmosphere.LearnedParameterizationSpectralDycore(
      model_ylm_map=grids.model,
      model_levels=grids.levels,
      model_orography=orographies.model,
      model_timestep=np.timedelta64(1, 'h'),
      modal_filter=_reference_modal_filter(grids.dycore),
      learned_physics=_FixedTendencies(tendencies),
      dycore_ylm_map=grids.dycore if separate else None,
      dycore_orography=orographies.dycore if separate else None,
      tracer_names=test_utils.TRACER_NAMES,
      parameterization_timestep=np.timedelta64(3600, 's'),
      dycore_substeps=3,
      time_integrator_cls=time_integrators.ImexRk3Sil,
      step_filter=step_filters.ModalFixedGlobalMeanFilter(
          ylm_grid=grids.dycore.ylm_grid, keys=('log_surface_pressure',)
      ),
      mesh=grids.model.mesh,
      sim_units=test_utils.SIM_UNITS,
  )


class SpectralDycoreTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='shared_grid', separate_dycore=False),
      dict(testcase_name='separate_dycore_grid', separate_dycore=True),
  )
  def test_matches_reference_model(self, separate_dycore):
    grids = test_utils.small_grids(separate_dycore)
    orographies = _build_orographies(grids)
    state = test_utils.initial_state(grids)
    tendencies = test_utils.tendencies(grids)

    reference = _reference_model(grids, orographies, tendencies)
    time = cx.field(jdt.to_datetime('2020-01-01T00:00'))  # pyrefly: ignore[bad-argument-type]
    reference.prognostics.set_value(state | {'time': time})
    reference.advance()
    expected = reference.prognostics.get_value()
    self.assertEqual(expected.pop('time'), time + np.timedelta64(1, 'h'))

    model_timesteps = _TIMESTEPS_CONFIG.build()
    self.assertEqual(model_timesteps.num_aggregation_steps, 1)
    self.assertEqual(model_timesteps.num_physics_steps, 1)
    self.assertEqual(
        model_timesteps.nondim_dycore_timestep(test_utils.SIM_UNITS),
        reference.dycore_dt,
    )
    spectral_dycore = _DYCORE_CONFIG.build(
        grids,
        model_timesteps,
        orographies.dycore,
        test_utils.SIM_UNITS,
        test_utils.TRACER_NAMES,
    )
    actual = spectral_dycore.step(state, tendencies)

    self.assertEqual(set(actual), set(expected))
    for k in expected:
      self.assertEqual(actual[k].coordinate, expected[k].coordinate, msg=k)
      changed = np.abs(expected[k].data - state[k].data).max()
      self.assertGreater(changed, 0.0, msg=f'{k} did not change')
      # The same operations run in the same order, so results are bitwise
      # identical, not just close.
      np.testing.assert_array_equal(actual[k].data, expected[k].data, err_msg=k)

  def test_orography_correction_is_the_only_parameter(self):
    grids = test_utils.small_grids(separate_dycore=True)
    orographies = _build_orographies(grids)
    spectral_dycore = _build_dycore(grids, orographies.dycore)
    params = jax.tree.leaves(nnx.state(spectral_dycore, nnx.Param))
    self.assertLen(params, 1)
    dycore_orography = orographies.dycore
    assert isinstance(
        dycore_orography, terrax_orographies.ModalOrographyWithCorrection
    )
    self.assertEqual(
        params[0].shape, dycore_orography.correction.get_value().shape
    )

  def test_state_with_time_raises(self):
    grids = test_utils.small_grids(separate_dycore=False)
    spectral_dycore = _build_dycore(grids, _build_orographies(grids).dycore)
    state = test_utils.initial_state(grids)
    time = cx.field(jdt.to_datetime('2020-01-01T00:00'))  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(ValueError, 'exclude time'):
      spectral_dycore.step(state | {'time': time}, test_utils.tendencies(grids))

  def test_missing_tendency_raises(self):
    grids = test_utils.small_grids(separate_dycore=False)
    spectral_dycore = _build_dycore(grids, _build_orographies(grids).dycore)
    tendencies = test_utils.tendencies(grids)
    del tendencies['specific_humidity']
    with self.assertRaisesRegex(ValueError, 'must match state keys'):
      spectral_dycore.step(test_utils.initial_state(grids), tendencies)

  def test_orography_on_model_grid_raises(self):
    grids = test_utils.small_grids(separate_dycore=True)
    with self.assertRaisesRegex(ValueError, 'dycore grid'):
      _build_dycore(grids, _build_orographies(grids).model)


class DycoreConfigTest(parameterized.TestCase):

  def test_filters_are_required(self):
    with self.assertRaisesRegex(TypeError, 'filters'):
      dycore.DycoreConfig()  # pyrefly: ignore[missing-argument]

  def test_filter_timescale_parsed_like_timesteps(self):
    grids = test_utils.small_grids(separate_dycore=False)
    dt = np.timedelta64(1200, 's')
    built = dycore.ModalFilterConfig(timescale='00:40:00', order=3).build(
        grids.dycore, dt, test_utils.SIM_UNITS
    )
    expected = dycore.ModalFilterConfig(timescale='40 minutes', order=3).build(
        grids.dycore, dt, test_utils.SIM_UNITS
    )
    self.assertEqual(built.attenuation, expected.attenuation)

  def test_unknown_conserved_prognostic_raises(self):
    grids = test_utils.small_grids(separate_dycore=False)
    config = dycore.DycoreConfig(
        filters=[],
        conserve_global_mean=['log_surface_pressure', 'temperature_variation'],
    )
    with self.assertRaisesRegex(
        ValueError, r"unknown prognostics \['temperature_variation'\]"
    ):
      _build_dycore(grids, _build_orographies(grids).dycore, config)

  @parameterized.named_parameters(
      dict(testcase_name='temperature', key='temperature'),
      dict(testcase_name='tracer', key='specific_humidity'),
  )
  def test_conserve_global_mean_holds_mean_fixed(self, key):
    grids = test_utils.small_grids(separate_dycore=False)
    orography_module = _build_orographies(grids).dycore
    state = test_utils.initial_state(grids)
    tendencies = test_utils.tendencies(grids)

    def global_mean(config):
      result = _build_dycore(grids, orography_module, config).step(
          state, tendencies
      )
      # The (longitude, total) wavenumber (0, 0) coefficient.
      return result[key].data[..., 0, 0]

    unconstrained = global_mean(dycore.DycoreConfig(filters=[]))
    conserved = global_mean(
        dycore.DycoreConfig(filters=[], conserve_global_mean=[key])
    )
    initial = state[key].data[..., 0, 0]
    self.assertGreater(np.abs(unconstrained - initial).max(), 0.0)
    np.testing.assert_array_equal(conserved, initial)


if __name__ == '__main__':
  absltest.main()
