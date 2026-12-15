"""Extra small-scale damping in a demo-config model's dynamical core, added at inference time.

A demo-config model (`neuralgcm.hybrid.atmosphere.LearnedParameterizationSpectralDycore`) applies its `modal_filter`
to every modal prognostic after each dycore step: two exponential filters, the same on every sigma level. `add_damping`
appends a `ModalDamping` to that sequence. It holds no parameters, so the learned weights are untouched; it changes only
how fast the dycore's state loses its smallest scales, everywhere or on the top sigma levels only (a sponge).

`ModalDamping` multiplies each modal field, once per dycore step, by `exp(-rate(l) * dt)` with
`rate(l) = shape(l / l_max) / timescale`, `shape(k) = ((k - cutoff) / (1 - cutoff)) ** (2 * order)` for `k > cutoff`,
else 0, as `terrax.core.spatial_filters.ExponentialModalFilter` does. `timescale` is thus the e-folding time of the
highest total wavenumber. With `top_levels`, the damping applies only to sigma levels `0 .. top_levels - 1` (level 0 is
the top of the model) and fields without sigma levels (log surface pressure) are left as they are.
"""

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


@dataclasses.dataclass(frozen=True)
class DampingSpec:
  """`add_damping`'s settings: the e-folding time in minutes of the highest total wavenumber, the filter's order and
  cutoff (`ModalDamping`), and the number of top sigma levels damped (None: all).
  """

  timescale_minutes: float
  order: int = 4
  cutoff: float = 0.0
  top_levels: int | None = None

  def __post_init__(self):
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
    """The damping rate (1/h) of each total wavenumber, on the levels it applies to."""
    k = np.asarray(total_wavenumber, dtype=float) / max_total_wavenumber
    shape = np.where(
        k > self.cutoff,
        ((k - self.cutoff) / (1 - self.cutoff)) ** (2 * self.order),
        0.0,
    )
    return shape * 60 / self.timescale_minutes

  def to_json(self) -> dict[str, float | int | None]:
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


def add_damping(model: api.Model, spec: DampingSpec) -> None:
  """Appends a `ModalDamping` of `spec` to the `modal_filter` of a demo-config `model`, in place.

  Raises:
    ValueError: the model's `modal_filter` is not a `SequentialModalFilter`, or it has fewer sigma levels than
      `spec.top_levels`.
  """
  current = model.modal_filter
  if not isinstance(current, spatial_filters.SequentialModalFilter):
    raise ValueError(
        f'expected a SequentialModalFilter modal_filter, got {type(current)}'
    )
  levels = model.model_levels
  if spec.top_levels is not None and (
      not isinstance(levels, coordinates.SigmaLevels)
      or spec.top_levels > levels.shape[0]
  ):
    raise ValueError(
        f'top_levels {spec.top_levels} needs at least that many sigma levels,'
        f' the model has {levels}'
    )
  damping = ModalDamping(
      ylm_map=current.ylm_map,
      attenuation=dycore_step_seconds(model) / (spec.timescale_minutes * 60),
      order=spec.order,
      cutoff=spec.cutoff,
      top_levels=spec.top_levels,
  )
  model.modal_filter = spatial_filters.SequentialModalFilter(
      filters=[*current.filters, damping], ylm_map=current.ylm_map
  )
