"""Inference-time dycore damping: its rate per wavenumber and level, and adding it to a demo-config model."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax
import numpy as np

from ngcm_tools import damping
from ngcm_tools.scoring import forecasts
from terrax.core import api
from terrax.core import coordinates
from terrax.core import spatial_filters
from terrax.core import spherical_harmonics
from terrax.training import checkpointing

_LEVELS = coordinates.SigmaLevels.equidistant(4)


def _ylm_map() -> spherical_harmonics.FixedYlmMapping:
  return spherical_harmonics.FixedYlmMapping(
      lon_lat_grid=coordinates.LonLatGrid.T21(),
      ylm_grid=coordinates.SphericalHarmonicGrid.T21(),
  )


def _ones(ylm_grid, levels=None) -> cx.Field:
  coordinate = cx.coords.compose(levels, ylm_grid) if levels else ylm_grid
  return cx.field(np.ones(coordinate.shape, np.float32), coordinate)


def _scale(filtered: cx.Field, ylm_grid, levels=None) -> np.ndarray:
  dims = ((levels.dims[0],) if levels else ()) + ylm_grid.dims
  return np.asarray(filtered.order_as(*dims).data)


class DampingTest(absltest.TestCase):

  def test_damps_each_wavenumber_at_the_specs_rate_on_every_level(self):
    ylm_map = _ylm_map()
    ylm_grid = ylm_map.ylm_grid
    spec = damping.DampingSpec(30.0, order=2, cutoff=0.25)
    dt_seconds = 600.0
    damping_filter = damping.ModalDamping(
        ylm_map=ylm_map,
        attenuation=dt_seconds / (spec.timescale_minutes * 60),
        order=spec.order,
        cutoff=spec.cutoff,
    )
    scale = _scale(
        damping_filter.filter_modal(_ones(ylm_grid, _LEVELS)),
        ylm_grid,
        _LEVELS,
    )
    total = ylm_grid.fields['total_wavenumber'].data
    expected = np.exp(
        -spec.rate_per_hour(total, total.max()) * dt_seconds / 3600
    )
    for level in range(_LEVELS.shape[0]):
      np.testing.assert_allclose(
          scale[level], np.broadcast_to(expected, scale[level].shape), rtol=1e-6
      )
    self.assertEqual(scale[0][:, total <= 0.25 * total.max()].min(), 1.0)
    np.testing.assert_allclose(
        scale[0][:, total == total.max()], np.exp(-1 / 3), rtol=1e-6
    )

  def test_top_levels_damps_only_those_and_leaves_surface_fields(self):
    ylm_map = _ylm_map()
    ylm_grid = ylm_map.ylm_grid
    damping_filter = damping.ModalDamping(
        ylm_map=ylm_map, attenuation=1.0, order=1, top_levels=2
    )
    filtered = damping_filter.filter_modal({
        'divergence': _ones(ylm_grid, _LEVELS),
        'log_surface_pressure': _ones(ylm_grid),
    })
    scale = _scale(filtered['divergence'], ylm_grid, _LEVELS)
    self.assertLess(scale[0].min(), 0.4)
    np.testing.assert_array_equal(scale[0], scale[1])
    np.testing.assert_array_equal(scale[2:], 1.0)
    np.testing.assert_array_equal(
        _scale(filtered['log_surface_pressure'], ylm_grid), 1.0
    )

  def test_spec_rejects_settings_out_of_range(self):
    for kwargs in (
        dict(timescale_minutes=0.0),
        dict(timescale_minutes=10.0, order=0),
        dict(timescale_minutes=10.0, cutoff=1.0),
        dict(timescale_minutes=10.0, top_levels=0),
        dict(timescale_minutes=10.0, target='nodal'),
    ):
      with self.subTest(**kwargs), self.assertRaises(ValueError):
        damping.DampingSpec(**kwargs)


class AddDampingTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = checkpointing.load_fiddle_json(
        forecasts.DEMO_MODEL_CONFIG.read_text()
    )

  def test_appends_to_the_modal_filter_and_keeps_the_parameters(self):
    model = api.Model.from_fiddle_config(self.config)
    original = list(model.modal_filter.filters)
    params = jax.tree.leaves(nnx.state(model, nnx.Param))
    damping.add_damping(model, damping.DampingSpec(6.0, order=4, top_levels=3))
    filters = model.modal_filter.filters
    self.assertIsInstance(
        model.modal_filter, spatial_filters.SequentialModalFilter
    )
    self.assertLen(filters, len(original) + 1)
    for kept, before in zip(filters, original):
      self.assertIs(kept, before)
    added = filters[-1]
    self.assertIsInstance(added, damping.ModalDamping)
    # the demo dycore steps 20 min, so a 6 min timescale is 20/6 per step
    self.assertAlmostEqual(added.attenuation, 1200 / 360)
    self.assertEqual((added.order, added.top_levels), (4, 3))
    for after, before in zip(
        jax.tree.leaves(nnx.state(model, nnx.Param)), params
    ):
      self.assertIs(after, before)

  def test_tendency_target_joins_the_learned_physics_filter(self):
    model = api.Model.from_fiddle_config(self.config)
    dycore_filters = list(model.modal_filter.filters)
    original = model.learned_physics.modal_filter
    damping.add_damping(
        model,
        damping.DampingSpec(
            5.0, order=4, top_levels=3, target=damping.TENDENCY
        ),
    )
    self.assertEqual(list(model.modal_filter.filters), dycore_filters)
    physics_filter = model.learned_physics.modal_filter
    self.assertIsInstance(physics_filter, spatial_filters.SequentialModalFilter)
    kept, added = physics_filter.filters
    self.assertIs(kept, original)
    # the demo's parameterization step is 1 h, so a 5 min timescale is 12 per step
    self.assertAlmostEqual(added.attenuation, 12.0)
    self.assertEqual(added.top_levels, 3)

  def test_refuses_more_top_levels_than_the_model_has(self):
    model = api.Model.from_fiddle_config(self.config)
    with self.assertRaisesRegex(ValueError, 'top_levels'):
      damping.add_damping(model, damping.DampingSpec(6.0, top_levels=33))


if __name__ == '__main__':
  absltest.main()
