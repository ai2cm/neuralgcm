"""Tests of the pending standard variables operator against terrax's."""

from absl.testing import absltest
import coordax as cx
from flax import nnx
import jax_datetime as jdt
from neuralgcm.plus.terrax_pending import observation_operators as pending_observation_operators
import numpy as np
from terrax.atmosphere import observation_operators
from terrax.core import coordinates
from terrax.core import orographies
from terrax.core import spherical_harmonics
from terrax.core import transforms
from terrax.core import units


class StandardVariablesObservationOperatorTest(absltest.TestCase):

  def test_correction_reads_inputs_that_are_not_state(self):
    grid = coordinates.LonLatGrid.T21()
    ylm_grid = coordinates.SphericalHarmonicGrid.T21()
    ylm_map = spherical_harmonics.FixedYlmMapping(
        lon_lat_grid=grid, ylm_grid=ylm_grid
    )
    source_coords = cx.coords.compose(
        coordinates.SigmaLevels.equidistant(12), ylm_grid
    )
    zero_like = lambda c: cx.field(np.zeros(c.shape), c)
    prognostics = {
        'divergence': zero_like(source_coords),
        'vorticity': zero_like(source_coords),
        'specific_humidity': zero_like(source_coords),
        'temperature': zero_like(source_coords),
        'log_surface_pressure': zero_like(ylm_grid),
        'time': cx.field(jdt.to_datetime('2001-01-01')),  # pyrefly: ignore[bad-argument-type]
    }
    pressure_levels = coordinates.PressureLevels.with_13_era5_levels()
    target_coords = cx.coords.compose(pressure_levels, grid)
    kwargs = dict(
        ylm_map=ylm_map,
        orography=orographies.ModalOrography(ylm_map=ylm_map, rngs=nnx.Rngs(0)),
        levels=pressure_levels,
        sim_units=units.DEFAULT_UNITS,
    )
    uncorrected = observation_operators.StandardVariablesObservationOperator(
        **kwargs, observation_correction=None
    )
    cls = pending_observation_operators.StandardVariablesObservationOperator
    corrected = cls(
        **kwargs,
        observation_correction=transforms.Sequential([
            transforms.SelectKeys('offset'),
            transforms.RenameKeys({'offset': 'temperature'}),
        ]),
        state_keys=tuple(k for k in prognostics if k != 'time'),
    )
    # On the lon-lat grid, so it could not be converted as a part of the state.
    offset = cx.field(np.full(target_coords.shape, 2.0), target_coords)
    query = {'temperature': target_coords, 'specific_humidity': target_coords}
    expected = uncorrected.observe(inputs=prognostics, query=query)
    actual = corrected.observe(
        inputs=prognostics | {'offset': offset}, query=query
    )
    with self.subTest('correction_reads_input'):
      cx.testing.assert_fields_allclose(
          actual['temperature'], expected['temperature'] + offset
      )
    with self.subTest('other_variables_unchanged'):
      cx.testing.assert_fields_allclose(
          actual['specific_humidity'], expected['specific_humidity']
      )
    with self.subTest('input_is_not_observed'):
      with self.assertRaisesRegex(ValueError, "'offset' not in"):
        corrected.observe(
            inputs=prognostics | {'offset': offset},
            query={'offset': target_coords},
        )


if __name__ == '__main__':
  absltest.main()
