"""Tests for model grids."""

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import spherical_harmonic
from neuralgcm.plus import grids
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import scales
from terrax.core import spherical_harmonics


class GridsConfigTest(parameterized.TestCase):

  def test_matches_demo_config_grids(self):
    # Grids of neuralgcm/training/ngcm_2_0/demo_hybrid_atmosphere_config.py,
    # which leaves the method of Fourier transforms to dinosaur.
    mesh = parallelism.Mesh()
    config = grids.GridsConfig(
        model=grids.ModelGridConfig(truncation=63),
        levels=grids.SigmaLevelsConfig(n_levels=32),
        dycore=grids.DycoreGridConfig(truncation=62),
    )
    built = config.build(mesh)

    def ylm_map(lon_lat_grid, ylm_grid):
      return spherical_harmonics.FixedYlmMapping(
          lon_lat_grid=lon_lat_grid,
          ylm_grid=ylm_grid,
          mesh=mesh,
          radius=scales.RADIUS.m,
          basis_as_jax_arrays=True,
          fourier_method='matmul',
      )

    expected_model = ylm_map(
        coordinates.LonLatGrid.TL63(), coordinates.SphericalHarmonicGrid.TL63()
    )
    expected_dycore = ylm_map(
        coordinates.LonLatGrid.construct(
            longitude_nodes=190,
            latitude_nodes=95,
            latitude_spacing='gauss',
            longitude_offset=0.0,
        ),
        coordinates.SphericalHarmonicGrid.with_wavenumbers(
            longitude_wavenumbers=63
        ),
    )
    self.assertEqual(built.model, expected_model)
    self.assertEqual(built.dycore, expected_dycore)
    self.assertEqual(built.levels, coordinates.SigmaLevels.equidistant(32))
    self.assertTrue(built.has_separate_dycore_grid)
    self.assertIsNotNone(built.to_dycore_regridder())
    self.assertIsNotNone(built.to_model_regridder())

  def test_shared_dycore_grid(self):
    config = grids.GridsConfig(
        model=grids.ModelGridConfig(truncation=31),
        levels=grids.SigmaLevelsConfig(n_levels=8),
    )
    built = config.build(parallelism.Mesh())
    self.assertIs(built.dycore, built.model)
    self.assertFalse(built.has_separate_dycore_grid)
    self.assertIsNone(built.to_dycore_regridder())
    self.assertIsNone(built.to_model_regridder())

  def test_equal_dycore_grid_is_shared(self):
    built = grids.ModelGrids.create(
        lon_lat_grid=coordinates.LonLatGrid.TL31(),
        ylm_grid=coordinates.SphericalHarmonicGrid.TL31(),
        levels=coordinates.SigmaLevels.equidistant(8),
        mesh=parallelism.Mesh(),
        radius=1.0,
        dycore_lon_lat_grid=coordinates.LonLatGrid.TL31(),
        dycore_ylm_grid=coordinates.SphericalHarmonicGrid.TL31(),
    )
    self.assertIs(built.dycore, built.model)

  def test_equal_but_distinct_grids_are_not_separate(self):
    def ylm_map():
      return spherical_harmonics.FixedYlmMapping(
          lon_lat_grid=coordinates.LonLatGrid.TL31(),
          ylm_grid=coordinates.SphericalHarmonicGrid.TL31(),
          mesh=parallelism.Mesh(),
          radius=1.0,
      )

    built = grids.ModelGrids(
        model=ylm_map(),
        dycore=ylm_map(),
        levels=coordinates.SigmaLevels.equidistant(8),
    )
    self.assertIsNot(built.dycore, built.model)
    self.assertFalse(built.has_separate_dycore_grid)
    self.assertIsNone(built.to_dycore_regridder())

  def test_even_truncation_raises(self):
    with self.assertRaisesRegex(ValueError, 'odd truncation'):
      grids.ModelGridConfig(truncation=62)

  @parameterized.named_parameters(
      dict(testcase_name='linear', dealiasing='linear', nodes=(63, 32)),
      dict(testcase_name='quadratic', dealiasing='quadratic', nodes=(94, 47)),
      dict(testcase_name='cubic', dealiasing='cubic', nodes=(125, 63)),
  )
  def test_dycore_nodes_follow_dealiasing(self, dealiasing, nodes):
    config = grids.DycoreGridConfig(truncation=30, dealiasing=dealiasing)
    lon_lat_grid = config.build_lon_lat_grid()
    self.assertEqual(lon_lat_grid.shape, nodes)
    self.assertEqual(
        lon_lat_grid.shape,
        (
            spherical_harmonic.Grid.with_wavenumbers(
                31, dealiasing=dealiasing
            ).nodal_shape
        ),
    )
    # Each grid resolves the truncation, so the model grids validate it.
    grids.GridsConfig(
        model=grids.ModelGridConfig(truncation=31),
        levels=grids.SigmaLevelsConfig(n_levels=8),
        dycore=config,
    ).build(parallelism.Mesh())

  def test_unknown_dealiasing_raises(self):
    with self.assertRaisesRegex(ValueError, 'Dealiasing must be one of'):
      grids.DycoreGridConfig(
          truncation=30,
          dealiasing='quartic',  # pyrefly: ignore[bad-argument-type]
      )

  def test_negative_dycore_truncation_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      grids.DycoreGridConfig(truncation=-1)

  def test_mismatched_radius_raises(self):
    mesh = parallelism.Mesh()
    model = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.TL31(),
        ylm_grid=coordinates.SphericalHarmonicGrid.TL31(),
        mesh=mesh,
        radius=1.0,
    )
    dycore = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=coordinates.LonLatGrid.TL31(),
        ylm_grid=coordinates.SphericalHarmonicGrid.TL31(),
        mesh=mesh,
        radius=2.0,
    )
    with self.assertRaisesRegex(ValueError, 'radius'):
      grids.ModelGrids(
          model=model,
          dycore=dycore,
          levels=coordinates.SigmaLevels.equidistant(8),
      )


if __name__ == '__main__':
  absltest.main()
