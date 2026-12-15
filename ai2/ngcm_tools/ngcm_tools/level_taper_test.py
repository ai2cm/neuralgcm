"""Tests for the learned physics' top-level tendency taper."""

from absl.testing import absltest
import coordax as cx
import fiddle as fdl
from flax import nnx
import jax
from neuralgcm.base import parameterizations
from ngcm_tools import demo_config
from ngcm_tools import level_taper
import numpy as np
from terrax.core import coordinates
from terrax.core import spherical_harmonics
from terrax.core import transforms

_LEVELS = coordinates.SigmaLevels.equidistant(4)
_GRID = coordinates.LonLatGrid.T21()


def _normal(rng, shape):
  return rng.normal(size=shape).astype(np.float32)


def _fields_on_levels(seed: int = 0) -> dict[str, cx.Field]:
  rng = np.random.default_rng(seed)
  volume = cx.coords.compose(_LEVELS, _GRID)
  return {
      'temperature': cx.field(_normal(rng, volume.shape), volume),
      'log_surface_pressure': cx.field(_normal(rng, _GRID.shape), _GRID),
  }


class TaperTopLevelsTest(absltest.TestCase):

  def test_scales_the_top_levels_and_leaves_the_rest(self):
    inputs = _fields_on_levels()
    taper = level_taper.TaperTopLevels(levels=_LEVELS, factors=(0.0, 0.5))
    out = taper(inputs)
    temperature = inputs['temperature'].data
    np.testing.assert_array_equal(out['temperature'].data[0], 0.0)
    np.testing.assert_array_equal(
        out['temperature'].data[1], 0.5 * temperature[1]
    )
    np.testing.assert_array_equal(out['temperature'].data[2:], temperature[2:])
    np.testing.assert_array_equal(
        out['log_surface_pressure'].data, inputs['log_surface_pressure'].data
    )

  def test_holds_no_variables(self):
    taper = level_taper.TaperTopLevels(levels=_LEVELS, factors=(0.0,))
    self.assertEmpty(jax.tree.leaves(nnx.state(taper)))

  def test_refuses_bad_factors(self):
    for factors, message in (
        ((), 'at least one'),
        ((0.0,) * 5, '5 factors for 4 levels'),
        ((-1.0,), '>= 0'),
        ((np.nan,), 'finite'),
    ):
      with self.subTest(factors=factors):
        with self.assertRaisesRegex(ValueError, message):
          level_taper.TaperTopLevels(levels=_LEVELS, factors=factors)


def _modal_parameterization(taper: transforms.TransformABC | None):
  """A ModalParameterization whose network returns fixed random tendencies."""
  ylm_map = spherical_harmonics.FixedYlmMapping(
      lon_lat_grid=_GRID,
      ylm_grid=coordinates.SphericalHarmonicGrid.T21(),
      radius=1.0,
  )
  volume = cx.coords.compose(_LEVELS, _GRID)
  rng = np.random.default_rng(1)
  tendencies = {
      k: cx.field(_normal(rng, volume.shape), volume)
      for k in ('u_component_of_wind', 'v_component_of_wind', 'temperature')
  } | {'log_surface_pressure': cx.field(_normal(rng, _GRID.shape), _GRID)}
  network = transforms.PrescribedFields(tendencies)
  scale = transforms.StandardizeFields(
      shifts=cx.field(0.0), scales=cx.field(2.0), from_normalized=True
  )
  return parameterizations.ModalParameterization(
      ylm_map=ylm_map,
      nodal_tendency_transform=network,
      tendency_transform=scale,
      tendency_taper=taper,
  )


class ModalParameterizationTaperTest(absltest.TestCase):

  def _inputs(self):
    modal = cx.coords.compose(_LEVELS, coordinates.SphericalHarmonicGrid.T21())
    surface = coordinates.SphericalHarmonicGrid.T21()
    return {
        k: cx.field(np.zeros(modal.shape), modal)
        for k in ('divergence', 'vorticity', 'temperature')
    } | {'log_surface_pressure': cx.field(np.zeros(surface.shape), surface)}

  def test_tapers_every_volume_tendency(self):
    factors = (0.0, 0.5)
    plain = _modal_parameterization(None)(self._inputs())
    tapered = _modal_parameterization(
        level_taper.TaperTopLevels(levels=_LEVELS, factors=factors)
    )(self._inputs())
    for k in ('divergence', 'vorticity', 'temperature'):
      with self.subTest(k):
        self.assertTrue(np.any(plain[k].data[0] != 0))
        np.testing.assert_array_equal(tapered[k].data[0], 0.0)
        np.testing.assert_allclose(
            tapered[k].data[1], 0.5 * plain[k].data[1], rtol=1e-6
        )
        np.testing.assert_array_equal(tapered[k].data[2:], plain[k].data[2:])
    np.testing.assert_array_equal(
        tapered['log_surface_pressure'].data,
        plain['log_surface_pressure'].data,
    )

  def test_leaves_the_model_state_unchanged(self):
    # a checkpoint saved without the taper must restore into a model with it
    plain = nnx.state(_modal_parameterization(None))
    tapered = nnx.state(
        _modal_parameterization(
            level_taper.TaperTopLevels(levels=_LEVELS, factors=(0.0,))
        )
    )
    self.assertEqual(jax.tree.structure(tapered), jax.tree.structure(plain))


class DemoConfigTaperTest(absltest.TestCase):

  def _physics(self, overrides):
    config = demo_config.build_config(
        'unused', *demo_config.split_overrides(overrides)
    )
    return config.model.learned_physics

  def test_default_has_no_taper(self):
    self.assertNotIn('tendency_taper', fdl.ordered_arguments(self._physics({})))

  def test_tapers_the_learned_physics_on_its_levels(self):
    physics = self._physics({'level_taper': [0, 0, 0.5]})
    taper = fdl.build(physics.tendency_taper)
    self.assertEqual(taper.factors, (0.0, 0.0, 0.5))
    self.assertEqual(taper.levels, fdl.build(physics.levels))
    self.assertEqual(taper.levels.shape, (32,))

  def test_refuses_an_empty_taper(self):
    with self.assertRaisesRegex(ValueError, 'level_taper'):
      demo_config.split_overrides({'level_taper': []})


if __name__ == '__main__':
  absltest.main()
