"""Tests that the pending interval diagnostic matches terrax's stateful one."""

from absl.testing import absltest
from absl.testing import parameterized
import chex
import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
from neuralgcm.plus.terrax_pending import diagnostics as pending_diagnostics
import numpy as np
from terrax.core import diagnostics
from terrax.core import typing


def _extract_increasing(x, *args, **kwargs):
  del args, kwargs  # Unused.
  return {'increasing': x['increasing']}


class FunctionalDiagnosticsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='plain', options={}),
      dict(
          testcase_name='accumulation_frequency_and_instant',
          options=dict(
              accumulation_frequency=np.timedelta64(2, 'h'),
              include_instant=True,
              include_dt_offset=True,
          ),
      ),
      dict(
          testcase_name='multiple_intervals',
          options=dict(
              interval={
                  '4h': np.timedelta64(4, 'h'),
                  '6h': np.timedelta64(6, 'h'),
              }
          ),
      ),
  )
  def test_interval_diagnostic_matches_terrax_module(self, options):
    """Stepping a state held by the caller gives the module's own values."""
    y_coord = cx.SizedAxis('y', 5)
    kwargs = (
        dict(
            interval=np.timedelta64(6, 'h'),
            resolution=np.timedelta64(2, 'h'),
            default_timedelta=np.timedelta64(1, 'h'),
        )
        | options
    )
    functional = pending_diagnostics.FunctionalIntervalDiagnostic(
        _extract_increasing, {'increasing': y_coord}, **kwargs
    )
    module = diagnostics.IntervalDiagnostic(
        _extract_increasing, {'increasing': y_coord}, **kwargs
    )
    with self.subTest('holds_no_state'):
      state_variables = nnx.state(functional, typing.SimulationVariable)
      self.assertEmpty(jax.tree.leaves(state_variables))
    state = functional.initial_state()
    with self.subTest('initial_state_is_reset_state'):
      module.reset_diagnostic_state()
      chex.assert_trees_all_equal(
          functional.values_of_state(state), module.diagnostic_values()
      )
    for i in range(9):
      x = {'increasing': cx.field(jnp.ones(5) * i, y_coord)}
      state = functional.updated_state(state, x)
      state = functional.clock_advanced_state(state, {})
      module(x)
      module.advance_clock({})
      with self.subTest(f'step_{i}'):
        chex.assert_trees_all_equal(
            functional.values_of_state(state), module.diagnostic_values()
        )

  def test_interval_diagnostic_expected_values(self):
    y_coord = cx.SizedAxis('y', 5)
    diagnostic = pending_diagnostics.FunctionalIntervalDiagnostic(
        _extract_increasing,
        {'increasing': y_coord},
        interval=np.timedelta64(3, 'h'),
        resolution=np.timedelta64(1, 'h'),
    )
    state = diagnostic.initial_state()
    one_hour = {'timedelta': jdt.to_timedelta(1, 'h')}
    for i in range(1, 6):
      value = cx.field(jnp.ones(5) * i, y_coord)
      state = diagnostic.updated_state(state, {'increasing': value})
      state = diagnostic.clock_advanced_state(state, one_hour)
    # The last three hourly values are 3, 4 and 5.
    cx.testing.assert_fields_allclose(
        diagnostic.values_of_state(state)['increasing'],
        cx.field(jnp.ones(5) * 12.0, y_coord),
    )


if __name__ == '__main__':
  absltest.main()
