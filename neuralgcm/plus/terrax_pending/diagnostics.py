"""Diagnostics whose state the caller holds, pending in ai2cm/terrax#10.

Copies of the stateless parents that pull request gives terrax's
`InstantDiagnostic` and `IntervalDiagnostic`. Delete this module and use
`terrax.core.diagnostics` once terrax has them.
"""

import abc
import dataclasses
from typing import Any, final

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import jax_datetime as jdt
import numpy as np
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import typing

Extract = diagnostics.Extract
# The interval diagnostic shares terrax's private clock helpers rather than
# copying them too.
# pylint: disable=protected-access
_check_and_get_periods = diagnostics._check_and_get_periods
_get_timedelta = diagnostics._get_timedelta
_update_clock = diagnostics._update_clock
# pylint: enable=protected-access


class FunctionalDiagnostic(nnx.Module, abc.ABC):
  """Base API for diagnostics whose state is held by the caller.

  The methods mirror those of `TemporalDiagnosticModule`, taking the state as
  an argument and returning the new state where the methods of a
  `DiagnosticModule` read and write the variables of the module. A subclass
  holds no state variables. A `DiagnosticModule` that holds the same state in
  variables is defined as a subclass of it in terrax.
  """

  @abc.abstractmethod
  def initial_state(self) -> typing.Pytree:
    """Returns the state before any update."""

  @abc.abstractmethod
  def updated_state(
      self, state: typing.Pytree, inputs, *args, **kwargs
  ) -> typing.Pytree:
    """Returns `state` updated from the inputs."""

  @abc.abstractmethod
  def clock_advanced_state(
      self, state: typing.Pytree, inputs: dict[str, Any]
  ) -> typing.Pytree:
    """Returns `state` after a time increment."""

  @abc.abstractmethod
  def values_of_state(self, state: typing.Pytree) -> dict[str, cx.Field]:
    """Returns the formatted diagnostics of `state`."""

  @final
  def __init_subclass__(cls, **kwargs):
    kwargs.setdefault('pytree', False)
    super().__init_subclass__(**kwargs)


@nnx.dataclass
class FunctionalInstantDiagnostic(FunctionalDiagnostic):
  """Tracks instant value of a dictionary of fields in a state the caller holds.

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate]

  def initial_state(self) -> dict[str, cx.Field]:
    """Returns the state before any update, of zeros."""
    return {
        k: cx.field(jnp.zeros(c.shape), c)
        for k, c in self.extract_coords.items()
    }

  def updated_state(
      self, state: dict[str, cx.Field], inputs, *args, **kwargs
  ) -> dict[str, cx.Field]:
    """Returns `state` with the values extracted from the inputs."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    unknown = set(diagnostics) - set(state)
    if unknown:
      raise KeyError(
          f'extract returned {sorted(unknown)}, which are not in'
          f' extract_coords: {sorted(state)}'
      )
    return state | diagnostics

  def clock_advanced_state(
      self, state: dict[str, cx.Field], inputs: dict[str, Any]
  ) -> dict[str, cx.Field]:
    """Returns `state`, which does not depend on a clock."""
    del inputs  # unused.
    return state

  def values_of_state(self, state: dict[str, cx.Field]) -> dict[str, cx.Field]:
    """Returns the formatted diagnostics of `state`."""
    return dict(state)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class IntervalDiagnosticState:
  """State of an `IntervalDiagnostic`, held outside the module.

  Attributes:
    dt_mod_freq: Time since the last sub-interval update.
    since_last_update: The accumulated values since the last sub-interval.
    latest_update: The accumulated values since the last clock advance when
      `accumulation_frequency` is set, otherwise empty.
    per_period: The accumulated values for each `resolution` sub-interval.
    instants: The most recent values when `include_instant` is set, otherwise
      empty.
  """

  dt_mod_freq: cx.Field
  since_last_update: dict[str, cx.Field]
  latest_update: dict[str, cx.Field]
  per_period: dict[str, cx.Field]
  instants: dict[str, cx.Field]


@nnx.dataclass
class FunctionalIntervalDiagnostic(FunctionalDiagnostic):
  """Tracks interval-accumulated values of fields in a state the caller holds.

  The state tracks values accumulated over time `interval`, discretized into
  sub-intervals of duration `resolution`. Time is held fixed between
  `clock_advanced_state` calls:
    * `updated_state` extracts diagnostic values and accumulates them for the
      current clock step (and updates `{k}_instant` immediately when
      `include_instant=True`).
    * `clock_advanced_state` advances the clock by `timedelta` (no larger than
      `resolution`). When `accumulation_frequency` is set, values accumulated
      since the previous clock advance are added to the sub-interval total
      only when the updated clock is a multiple of `accumulation_frequency`, and
      the per-step accumulator (`latest_update`) is reset to zero. When the
      clock reaches `resolution`, the completed sub-interval total is committed
      to `per_period`.

  `values_of_state` returns the accumulated values over the last completed
  `interval` (not including in-progress accumulation since the last completed
  `resolution` sub-interval), along with `{k}_instant` from the most recent
  `updated_state` if `include_instant=True`. If `include_dt_offset=True`,
  `timedelta_since_sub_interval` is also included, primarily for debugging.

  Examples::

    # 6-hour cumulative precipitation, with output resolution of up to 2 hours.
    six_hr = np.timedelta64(6, 'h')
    two_hr = np.timedelta64(2, 'h')
    FunctionalIntervalDiagnostic(
        get_precip, precip_coords, six_hr, resolution=two_hr
    )

    # weekly accumulated temperature, with output resolution of up to 1 day.
    # Note: To obtain a weekly mean, you must explicitly divide the result
    # by the number of accumulation steps (7 in this case) downstream.
    seven_days = np.timedelta64(7, 'D')
    one_day = np.timedelta64(1, 'D')
    FunctionalIntervalDiagnostic(
        get_temp, temp_coords, seven_days, resolution=one_day
    )

  Attributes:
    extract: A callable that computes diagnostic values.
    extract_coords: Coordinates for each of the diagnostic fields keyed by name.
    interval: The total time interval or a dictionary of time intervals over
      which to compute accumulated diagnostics.
    resolution: The duration of sub-intervals over which values are accumulated.
    default_timedelta: Time increment to use in `clock_advanced_state` if
      explicit `timedelta` is not provided in the inputs. If specified,
      `resolution` (and `accumulation_frequency`, if set) must be a multiple of
      `default_timedelta`.
    accumulation_frequency: Optional frequency at which diagnostic values are
      accumulated in `clock_advanced_state`. If specified, `resolution` must be
      a multiple of `accumulation_frequency`.
    include_instant: Whether to include `{k}_instant` diagnostics with values
      from the most recent `updated_state`.
    include_dt_offset: Whether to include `timedelta_since_sub_interval` for the
      time since the last sub-interval update.
    interval_axis: The coordinate axis for the interval dimension.
    periods: The number of `resolution` sub-intervals that are tracked.
  """

  extract: Extract = nnx.data()
  extract_coords: dict[str, cx.Coordinate]
  interval: np.timedelta64 | dict[str, np.timedelta64]
  resolution: np.timedelta64
  default_timedelta: np.timedelta64 | None = None
  accumulation_frequency: np.timedelta64 | None = None
  include_instant: bool = False
  include_dt_offset: bool = False
  interval_axis: coordinates.TimeDelta = nnx.static(init=False)
  periods: int = nnx.static(init=False)

  def __post_init__(self):
    if isinstance(self.interval, np.timedelta64):
      self._intervals = {'': self.interval}
    else:
      self._intervals = self.interval

    max_interval = np.timedelta64(0, 's')
    for name, interval in self._intervals.items():
      _check_and_get_periods(interval, self.resolution, f'interval[{name}]')
      max_interval = max(max_interval, interval)

    self.periods = _check_and_get_periods(
        max_interval, self.resolution, 'max_interval'
    )

    if self.accumulation_frequency is not None:
      if self.resolution % self.accumulation_frequency != np.timedelta64(
          0, 's'
      ):
        raise ValueError(
            f'{self.resolution=} must be a multiple of '
            f'{self.accumulation_frequency=}.'
        )
      if self.default_timedelta is not None:
        timedelta = self.default_timedelta
        if self.accumulation_frequency % timedelta != np.timedelta64(0, 's'):
          raise ValueError(
              f'{self.accumulation_frequency=} must be a multiple of '
              f'{self.default_timedelta=}.'
          )

    interval_deltas = np.arange(-self.periods, 0) * self.resolution
    self.interval_axis = coordinates.TimeDelta(interval_deltas)

  def initial_state(self) -> IntervalDiagnosticState:
    """Returns the state before any update, of zeros."""
    zeros = lambda c: cx.field(jnp.zeros(c.shape), c)
    with_intrvl = lambda c: cx.coords.compose(self.interval_axis, c)
    coords = self.extract_coords
    has_latest = self.accumulation_frequency is not None
    return IntervalDiagnosticState(
        dt_mod_freq=cx.field(jdt.Timedelta()),  # pyrefly: ignore[bad-argument-type]
        since_last_update={k: zeros(c) for k, c in coords.items()},
        latest_update=(
            {k: zeros(c) for k, c in coords.items()} if has_latest else {}
        ),
        per_period={k: zeros(with_intrvl(c)) for k, c in coords.items()},
        instants=(
            {k: zeros(c) for k, c in coords.items()}
            if self.include_instant
            else {}
        ),
    )

  def clock_advanced_state(
      self, state: IntervalDiagnosticState, inputs: dict[str, Any]
  ) -> IntervalDiagnosticState:
    """Returns `state` with the clock advanced and accumulations updated.

    Args:
      state: The state to advance.
      inputs: A dictionary holding `timedelta` when the module has no
        `default_timedelta`.
    """
    timedelta = _get_timedelta(inputs, self.default_timedelta)
    dt = state.dt_mod_freq + timedelta
    should_accumulate = None
    if self.accumulation_frequency is not None:
      freq = jdt.to_timedelta(self.accumulation_frequency)
      should_accumulate = (dt == freq * (dt // freq)).data
    new_dt, is_update_step = _update_clock(dt, self.resolution)

    new_since_last = {}
    new_latest = dict(state.latest_update)
    new_per_period = {}
    for k in self.extract_coords:
      per_period = state.per_period[k]
      since_last = state.since_last_update[k]
      if should_accumulate is not None:
        v = state.latest_update[k]
        inc = jax.lax.cond(
            should_accumulate,
            lambda x: x,
            cx.field(0.0).broadcast_like,
            v,
        )
        since_last = since_last + inc
        new_latest[k] = cx.field(0.0).broadcast_like(v)

      def _update_per_period(per_period, since_last):
        updated = jnp.concatenate([per_period[1:], since_last[None]])
        return jnp.where(is_update_step, updated, per_period)

      i_ax = self.interval_axis
      per_period = per_period.untag(i_ax)
      update_per_period = cx.cmap(_update_per_period, out_axes=per_period.dims)
      new_per_period[k] = update_per_period(per_period, since_last).tag(i_ax)
      new_since_last[k] = jax.lax.cond(
          is_update_step,
          cx.field(0.0).broadcast_like,
          lambda x: x,
          since_last,
      )
    return IntervalDiagnosticState(
        dt_mod_freq=new_dt,  # pyrefly: ignore[bad-argument-type]
        since_last_update=new_since_last,
        latest_update=new_latest,
        per_period=new_per_period,
        instants=state.instants,
    )

  def values_of_state(self, state: IntervalDiagnosticState) -> typing.Pytree:
    """Returns the formatted diagnostics of `state`."""
    values = {}
    periods = self.periods
    for name, interval in self._intervals.items():
      target_period = interval // self.resolution
      index = periods - int(target_period)
      for k, v in state.per_period.items():
        # pylint: disable=cell-var-from-loop
        sum_fn = cx.cmap(lambda x: jnp.sum(x[index:], axis=0))
        # pylint: enable=cell-var-from-loop
        sum_over_intervals = sum_fn(v.untag(self.interval_axis))
        out_key = f'{k}_{name}' if name else k
        values[out_key] = sum_over_intervals
    if self.include_instant:
      for k, v in state.instants.items():
        values[k + '_instant'] = v
    if self.include_dt_offset:
      values['timedelta_since_sub_interval'] = state.dt_mod_freq
    return values

  def updated_state(
      self, state: IntervalDiagnosticState, inputs, *args, **kwargs
  ) -> IntervalDiagnosticState:
    """Returns `state` with the values extracted from the inputs accumulated."""
    diagnostics = self.extract(inputs, *args, **kwargs)
    to_latest = self.accumulation_frequency is not None
    target = dict(state.latest_update if to_latest else state.since_last_update)
    instants = dict(state.instants)
    for k, v in diagnostics.items():
      if k in self.extract_coords:
        target[k] = target[k] + v
        if self.include_instant:
          instants[k] = v.order_as(self.extract_coords[k])
    return IntervalDiagnosticState(
        dt_mod_freq=state.dt_mod_freq,
        since_last_update=state.since_last_update if to_latest else target,
        latest_update=target if to_latest else state.latest_update,
        per_period=state.per_period,
        instants=instants,
    )
