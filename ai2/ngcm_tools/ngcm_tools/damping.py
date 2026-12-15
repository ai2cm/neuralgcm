"""Extra small-scale damping of a demo-config model, added at inference time.

A demo-config model (`neuralgcm.hybrid.atmosphere.LearnedParameterizationSpectralDycore`) applies its `modal_filter`
to every modal prognostic after each dycore step: two exponential filters, the same on every sigma level. Its learned
physics applies a third (`learned_physics.modal_filter`) to the tendencies it gives once per parameterization step.
`add_damping` appends a `ModalDamping` to one of them (`DampingSpec.target`): to the dycore's (`STATE`), damping the
state's smallest scales faster, or to the learned physics' (`TENDENCY`), passing less of the tendencies' smallest
scales to the dycore. Either way everywhere or on the top sigma levels only (a sponge). It holds no parameters, so the
learned weights are untouched.

`ModalDamping` multiplies each modal field, once per step `dt` of the filter it joins, by `exp(-rate(l) * dt)` with
`rate(l) = shape(l / l_max) / timescale`, `shape(k) = ((k - cutoff) / (1 - cutoff)) ** (2 * order)` for `k > cutoff`,
else 0, as `terrax.core.spatial_filters.ExponentialModalFilter` does (and as its `from_timescale` sets the learned
physics' filter, with `dt` the parameterization step). For the state, `timescale` is thus the e-folding time of the
highest total wavenumber; for the tendencies, that wavenumber's tendency is multiplied by `exp(-dt / timescale)`. With `top_levels`, the damping applies only to sigma levels `0 .. top_levels - 1` (level 0 is
the top of the model) and fields without sigma levels (log surface pressure) are left as they are.
"""

import argparse
import dataclasses

import coordax as cx
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from terrax.core import api
from terrax.core import coordinates
from terrax.core import spatial_filters
from terrax.core import spherical_harmonics

# `DampingSpec.target`s: the dycore's state after each dycore step, or the learned physics' tendencies
STATE = 'state'
TENDENCY = 'tendency'


@dataclasses.dataclass(frozen=True)
class DampingSpec:
  """`add_damping`'s settings: the timescale in minutes of the highest total wavenumber, the filter's order and
  cutoff (`ModalDamping`), the number of top sigma levels damped (None: all), and what is damped (`STATE` or
  `TENDENCY`).
  """

  timescale_minutes: float
  order: int = 4
  cutoff: float = 0.0
  top_levels: int | None = None
  target: str = STATE

  def __post_init__(self):
    if self.target not in (STATE, TENDENCY):
      raise ValueError(
          f'target must be {STATE!r} or {TENDENCY!r}, got {self.target!r}'
      )
    if not self.timescale_minutes > 0:
      raise ValueError(
          f'timescale_minutes must be positive, got {self.timescale_minutes}'
      )
    if self.order < 1:
      raise ValueError(f'order must be at least 1, got {self.order}')
    if not 0 <= self.cutoff < 1:
      raise ValueError(f'cutoff must be in [0, 1), got {self.cutoff}')
    if self.top_levels is not None and self.top_levels < 1:
      raise ValueError(f'top_levels must be at least 1, got {self.top_levels}')

  def rate_per_hour(
      self, total_wavenumber: np.ndarray, max_total_wavenumber: int
  ) -> np.ndarray:
    """The damping rate (1/h) of each total wavenumber, on the levels it applies to; for `TENDENCY`, the log of the
    factor its tendency is multiplied by, per hour of parameterization step."""
    k = np.asarray(total_wavenumber, dtype=float) / max_total_wavenumber
    shape = np.where(
        k > self.cutoff,
        ((k - self.cutoff) / (1 - self.cutoff)) ** (2 * self.order),
        0.0,
    )
    return shape * 60 / self.timescale_minutes

  def to_json(self) -> dict[str, float | int | str | None]:
    return dataclasses.asdict(self)


@nnx.dataclass
class ModalDamping(spatial_filters.ModalSpatialFilter):
  """An exponential modal filter, of `attenuation = dt / timescale` per application, on all levels or the top
  `top_levels` sigma levels only. See the module docstring."""

  ylm_map: spherical_harmonics.FixedYlmMapping
  attenuation: float
  order: int
  cutoff: float = 0.0
  top_levels: int | None = None

  def _filter_field(self, x: cx.Field) -> cx.Field:
    ylm_grid = cx.coords.extract(
        x.coordinate, coordinates.SphericalHarmonicGrid
    )
    mask = None
    if self.top_levels is not None:
      try:
        sigma = cx.coords.extract(x.coordinate, coordinates.SigmaLevels)
      except ValueError:
        return x
      mask = cx.field(
          (np.arange(sigma.shape[0]) < self.top_levels).astype(np.float32),
          sigma,
      )
    ls = ylm_grid.fields['total_wavenumber']
    a, c, p = self.attenuation, self.cutoff, self.order
    with jax.ensure_compile_time_eval():
      k = ls / ls.data.max()
      exponent = cx.cpmap(
          lambda k: jnp.where(k > c, -a * ((k - c) / (1 - c)) ** (2 * p), 0.0)
      )(k)
      if mask is not None:
        exponent = cx.cmap(lambda e, m: e * m)(exponent, mask)
      scale = cx.cpmap(jnp.exp)(exponent)
    return x * scale

  def filter_modal(self, inputs):
    return jax.tree.map(self._filter_field, inputs, is_leaf=cx.is_field)

  def __call__(self, inputs):
    return self.ylm_map.to_nodal(
        self.filter_modal(self.ylm_map.to_modal(inputs))
    )


def dycore_step_seconds(model: api.Model) -> float:
  """The length in seconds of one of a demo-config model's dycore steps, each followed by its `modal_filter`."""
  return (
      model.parameterization_timestep / np.timedelta64(1, 's')
  ) / model.dycore_substeps


def parameterization_step_seconds(model: api.Model) -> float:
  """The length in seconds of a demo-config model's parameterization step, after each of which its learned physics
  filters its tendencies."""
  return model.parameterization_timestep / np.timedelta64(1, 's')


def add_damping(model: api.Model, spec: DampingSpec) -> None:
  """Appends a `ModalDamping` of `spec` to the dycore's `modal_filter` (`STATE`) or the learned physics'
  (`TENDENCY`) of a demo-config `model`, in place.

  Raises:
    ValueError: the dycore's `modal_filter` is not a `SequentialModalFilter` or the learned physics' is neither an
      `ExponentialModalFilter` nor unset, or the model has fewer sigma levels than `spec.top_levels`.
  """
  levels = model.model_levels
  if spec.top_levels is not None and (
      not isinstance(levels, coordinates.SigmaLevels)
      or spec.top_levels > levels.shape[0]
  ):
    raise ValueError(
        f'top_levels {spec.top_levels} needs at least that many sigma levels,'
        f' the model has {levels}'
    )

  def damping(ylm_map, dt_seconds: float) -> ModalDamping:
    return ModalDamping(
        ylm_map=ylm_map,
        attenuation=dt_seconds / (spec.timescale_minutes * 60),
        order=spec.order,
        cutoff=spec.cutoff,
        top_levels=spec.top_levels,
    )

  if spec.target == STATE:
    current = model.modal_filter
    if not isinstance(current, spatial_filters.SequentialModalFilter):
      raise ValueError(
          f'expected a SequentialModalFilter modal_filter, got {type(current)}'
      )
    model.modal_filter = spatial_filters.SequentialModalFilter(
        filters=[
            *current.filters,
            damping(current.ylm_map, dycore_step_seconds(model)),
        ],
        ylm_map=current.ylm_map,
    )
    return
  physics = model.learned_physics
  current = physics.modal_filter
  if current is not None and not isinstance(
      current, spatial_filters.ExponentialModalFilter
  ):
    raise ValueError(
        'expected an ExponentialModalFilter learned_physics.modal_filter, got'
        f' {type(current)}'
    )
  ylm_map = physics.ylm_map
  physics.modal_filter = spatial_filters.SequentialModalFilter(
      filters=[
          *([current] if current is not None else []),
          damping(ylm_map, parameterization_step_seconds(model)),
      ],
      ylm_map=ylm_map,
  )


def add_arguments(parser: argparse.ArgumentParser) -> None:
  """Adds the `--damping-*` options that `spec_from_args` reads to `parser`."""
  parser.add_argument(
      '--damping-timescale-minutes',
      type=float,
      metavar='M',
      help=(
          'add damping of timescale M minutes at the highest total wavenumber'
          ' (training checkpoints only); default none'
      ),
  )
  parser.add_argument(
      '--damping-order',
      type=int,
      default=4,
      help="the added damping's order: its rate goes as l**(2*order)",
  )
  parser.add_argument(
      '--damping-cutoff',
      type=float,
      default=0.0,
      help='the added damping is zero up to this fraction of the highest l',
  )
  parser.add_argument(
      '--damping-top-levels',
      type=int,
      metavar='N',
      help='add the damping on the top N sigma levels only; default all',
  )
  parser.add_argument(
      '--damping-target',
      choices=(STATE, TENDENCY),
      default=STATE,
      help=(
          "add the damping to the dycore's state or to the learned physics'"
          ' tendencies'
      ),
  )


def spec_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> DampingSpec | None:
  """The `DampingSpec` `add_arguments`' options give, None without `--damping-timescale-minutes`; calls
  `parser.error` on invalid settings."""
  if args.damping_timescale_minutes is None:
    if args.damping_top_levels is not None:
      parser.error('--damping-top-levels needs --damping-timescale-minutes')
    return None
  try:
    return DampingSpec(
        args.damping_timescale_minutes,
        order=args.damping_order,
        cutoff=args.damping_cutoff,
        top_levels=args.damping_top_levels,
        target=args.damping_target,
    )
  except ValueError as error:
    parser.error(f'damping: {error}')
