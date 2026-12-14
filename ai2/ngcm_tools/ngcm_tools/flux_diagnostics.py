"""Learned 6-hour-mean surface and top-of-atmosphere flux diagnostics.

`add_flux_diagnostics` extends the demo config (`demo_config.build_config`) so
the model also predicts the eight radiative and turbulent fluxes ACE2-ERA5
predicts (`FLUX_VARS`), each the mean over (t-6h, t] in W m**-2, as an
atmosphere coupled to an ocean every 6 h needs them. The existing model, its
losses and their weights are unchanged.

The model: a learned head (`FLUX_HEAD_KEY` in `tendency_diagnostics`) evaluates
an observation tower at every 1-hour parameterization step on the state at the
start of the step, so each evaluation predicts that hour's mean flux; a 6-hour
`IntervalDiagnostic` sums six of them, divided by 6. This is how the demo
diagnoses `total_precipitation_6hr`, except that the fluxes are learned rather
than closed by a budget. The tower is a new one, like the surface observation
operator's (same features, including its stochastic forcing, and the same
architecture), so the head adds parameters only under its own key, from its
own random-number stream. Operator `FLUX_DATA_KEY` serves the diagnostic, so
the model can be queried for the fluxes like any other observation.

Training: the targets are dataset `FLUX_DATA_KEY`, which `open_flux_targets`
derives lazily from our ERA5 6-hour-mean flux store. The loss is the
precipitation loss's (nodal and spectral CRPS, with the lead-time 0 entries
masked, since a 6-hour diagnostic has no value at initialization), with each
flux scaled by the inverse of its standard deviation (`FLUX_STATS`), weighted
by `loss_weight` in nodal and in spectral space. The online evaluation adds the
fluxes' RMSE at the evaluation lead times.

Frozen core (`freeze_all_but_flux_heads`): trains only the head, on top of a
model trained without it, so the rest of the model stays bitwise that model's.
At a fresh start `LoadFrozenCore` sets every persistent variable but the head's
(parameters, normalization statistics, orography, ...) from the EMA parameters
and other persistent variables of a training checkpoint of that model, and the
normalization statistics are collected for the head alone. The trainer
optimizes, and averages (EMA), only the head's parameters
(`is_flux_head_variable`); everything else is in its `non_params`, which no
step changes. The head reads the model state through a `StopGradient`
(`add_flux_diagnostics(..., stop_gradient_inputs=True)`), so its gradients stop
at its inputs. The other losses are kept: they do not depend on the head's
parameters, so they add nothing to its gradient.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

import coordax as cx
import fiddle as fdl
from fiddle import selectors
from flax import nnx
import jax
from neuralgcm.base import defaults
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
import numpy as np
from terrax.core import coordinates
from terrax.core import diagnostics
from terrax.core import feature_transforms as f_tx
from terrax.core import learned_transforms
from terrax.core import observation_operators
from terrax.core import parallelism
from terrax.core import transforms as tx
from terrax.core import typing
from terrax.metrics import aggregation
from terrax.metrics import deterministic_metrics
from terrax.metrics import evaluators
from terrax.metrics import probabilistic_losses
from terrax.metrics import scaling
from terrax.metrics import weighting
from terrax.training import checkpointing as training_checkpointing
from terrax.training import model_calibrators
import xarray

# nnx names a module shared by several parents after the first of them in key
# order, and `operators` comes first. These keys sort after those of the
# existing operators and diagnostics whose modules the head shares, so those
# modules keep their (checkpoint) paths and the head's parameters are all new
# paths under `operators/FLUX_DATA_KEY`.
FLUX_DATA_KEY = 'era5:surface_and_toa_fluxes'
FLUX_HEAD_KEY = 'surface_and_toa_fluxes'
FLUX_UNITS = 'watt / meter**2'

# ACE2-ERA5's names, each positive in the direction it names (upward for the
# latent and sensible heat fluxes), with how it derives from the store's ERA5
# fields (positive downward): (added fields, subtracted fields).
_FLUX_FROM_ERA5 = {
    'DSWRFsfc': (('surface_solar_radiation_downwards',), ()),
    'DLWRFsfc': (('surface_thermal_radiation_downwards',), ()),
    'USWRFsfc': (
        ('surface_solar_radiation_downwards',),
        ('surface_net_solar_radiation',),
    ),
    'ULWRFsfc': (
        ('surface_thermal_radiation_downwards',),
        ('surface_net_thermal_radiation',),
    ),
    'USWRFtoa': (
        ('toa_incident_solar_radiation',),
        ('top_net_solar_radiation',),
    ),
    'ULWRFtoa': ((), ('top_net_thermal_radiation',)),
    'LHTFLsfc': ((), ('surface_latent_heat_flux',)),
    'SHTFLsfc': ((), ('surface_sensible_heat_flux',)),
}
FLUX_VARS = tuple(_FLUX_FROM_ERA5)

# Area-weighted global mean and standard deviation (over space and time, W
# m**-2) of each flux, from 800 random times of 1979-01 to 1994-09 of the
# store.
FLUX_STATS = {
    'DSWRFsfc': (188.2, 236.9),
    'DLWRFsfc': (338.0, 74.21),
    'USWRFsfc': (24.42, 53.66),
    'ULWRFsfc': (395.6, 77.11),
    'USWRFtoa': (97.76, 116.9),
    'ULWRFtoa': (242.5, 43.32),
    'LHTFLsfc': (80.4, 73.38),
    'SHTFLsfc': (16.19, 41.61),
}

_STEPS_PER_INTERVAL = 6  # 1-hour parameterization steps in a 6-hour mean


def _timedelta(hours: int) -> fdl.Config:
  # as a Config, as auto_config makes it, so the config serializes
  return fdl.Config(np.timedelta64, hours, 'h')


def open_flux_targets(path: str) -> xarray.Dataset:
  """`FLUX_VARS` from the ERA5 6-hour-mean flux store at `path`, lazily.

  The store's fields are ERA5's, positive downward. The returned fields are
  derived with dask, chunked as the store is, so a training sample reads only
  the chunks it needs.
  """
  source = xarray.open_zarr(path, chunks={})
  fluxes = {}
  for name, (added, subtracted) in _FLUX_FROM_ERA5.items():
    flux = 0
    for k in added:
      flux = flux + source[k]
    for k in subtracted:
      flux = flux - source[k]
    fluxes[name] = flux.astype(np.float32).assign_attrs(
        units='W m**-2',
        cell_methods=source[(added or subtracted)[0]].attrs.get(
            'cell_methods', ''
        ),
    )
  return xarray.Dataset(fluxes, attrs=source.attrs)


def _only(nodes: list[Any], what: str) -> Any:
  if len(nodes) != 1:
    raise ValueError(
        f'expected one {what} in the demo config, found {len(nodes)}'
    )
  return nodes[0]


def _surface_tower(model: fdl.Config) -> fdl.Config:
  """The surface observation operator's tower in the demo model config."""
  return _only(
      [
          node
          for node in selectors.select(
              model,
              learned_transforms.ForwardTowerTransform.build_using_factories,
          )
          if set(node.__arguments__.get('target_split_axes', ()))
          == set(demo.CORE_SURFACE_VARS)
      ],
      'surface observation tower',
  )


def _flux_head(
    model: fdl.Config, rng_seed: int, stop_gradient_inputs: bool
) -> fdl.Config:
  """Config of the flux head's `IntervalDiagnostic`."""
  surface = _surface_tower(model)
  raw_features, stream_norm, *post_norm = (
      surface.inputs_transform.__arguments__[0]
  )
  if stop_gradient_inputs:
    # the features are computed by modules the head shares with the model
    raw_features = fdl.Config(
        tx.Sequential, [raw_features, fdl.Config(tx.StopGradient)]
    )
  grid = fdl.Config(coordinates.LonLatGrid.TL63)
  tower = demo._build_normalized_forward_tower.as_buildable(  # pylint: disable=protected-access
      input_shapes=surface.input_shapes,
      target_split_axes={k: fdl.Config(cx.Scalar) for k in FLUX_VARS},
      raw_features=raw_features,
      tower_factory=surface.tower_factory,
      concat_dims=surface.concat_dims,
      rngs=fdl.Config(nnx.Rngs, rng_seed),
      mesh=surface.mesh,
      independent_axes=stream_norm.independent_axes,
      post_norm_transforms=tuple(post_norm),
      result_sharding_schema=surface.result_sharding_schema,
  )
  standardize = fdl.Config(
      tx.StandardizeFields,
      shifts={k: fdl.Config(cx.field, FLUX_STATS[k][0]) for k in FLUX_VARS},
      scales={k: fdl.Config(cx.field, FLUX_STATS[k][1]) for k in FLUX_VARS},
      from_normalized=True,
  )
  hourly_flux = fdl.Config(
      observation_operators.TransformObservationOperator,
      fdl.Config(tx.Sequential, [tower, standardize]),
  )
  coords = {k: grid for k in FLUX_VARS}
  return fdl.Config(
      diagnostics.IntervalDiagnostic,
      fdl.Config(
          diagnostics.ExtractFixedQueryObservations,
          observation_operator=hourly_flux,
          query=coords,
          prognostics_arg_key='prognostics',
          transform=fdl.Config(
              tx.ScaleFields, fdl.Config(cx.field, 1 / _STEPS_PER_INTERVAL)
          ),
      ),
      coords,
      interval=_timedelta(_STEPS_PER_INTERVAL),
      resolution=_timedelta(1),
  )


def _add_to_model(
    model: fdl.Config, rng_seed: int, stop_gradient_inputs: bool
) -> None:
  if FLUX_HEAD_KEY in model.tendency_diagnostics:
    raise ValueError(f'the model already has {FLUX_HEAD_KEY!r}')
  step = model.parameterization_timestep
  step = fdl.build(step) if isinstance(step, fdl.Buildable) else step
  if step != np.timedelta64(1, 'h'):
    raise ValueError(
        f'the head assumes 1-hour parameterization steps, not {step}'
    )
  head = _flux_head(model, rng_seed, stop_gradient_inputs)
  model.tendency_diagnostics = {
      **model.tendency_diagnostics,
      FLUX_HEAD_KEY: head,
  }
  model.operators = {
      **model.operators,
      FLUX_DATA_KEY: fdl.Config(
          observation_operators.TransformObservationOperator,
          fdl.Config(f_tx.DiagnosticValueFeatures, head),
      ),
  }
  model.units_mapping = {
      **(model.units_mapping or defaults.DEFAULT_UNITS_MAPPING),
      **{k: FLUX_UNITS for k in FLUX_VARS},
  }


def _flux_spec(precip_spec: dict[str, Any]) -> dict[str, Any]:
  """A data spec for the fluxes on the coordinates of the precip's."""
  [coord] = [v for k, v in precip_spec.items() if k != 'time']
  return {k: coord for k in FLUX_VARS} | (
      {'time': precip_spec['time']} if 'time' in precip_spec else {}
  )


def _flux_loss_evaluator() -> fdl.Config:
  zero_lead = fdl.Config(
      scaling.CoordinateMaskScaler,
      mask_coord=fdl.Config(coordinates.TimeDelta, [_timedelta(0)]),
      masked_value=0.0,
      unmasked_value=1.0,
  )
  name = 'crps_with_time_mask'
  return fdl.Config(
      evaluators.Evaluator,
      metrics={name: fdl.Config(probabilistic_losses.CRPS, {})},
      getters={
          name: fdl.Config(
              tx.ScaleFields,
              {
                  k: fdl.Config(cx.field, 1 / FLUX_STATS[k][1])
                  for k in FLUX_VARS
              },
          )
      },
      aggregators={
          name: fdl.Config(
              aggregation.Aggregator,
              dims_to_reduce=demo._DEFAULT_REDUCE_DIMS,  # pylint: disable=protected-access
              weight_by=[
                  fdl.Config(weighting.GridAreaWeighting),
                  fdl.Config(
                      weighting.SigmoidWavenumberWeighting,
                      cutoff_wavenumber=50.0,
                      inflection_factor=0.7,
                      width_factor=0.1,
                  ),
              ],
              scale_by=[
                  fdl.Config(scaling.WavenumberScaler, power=0.5),
                  fdl.Config(
                      scaling.GeneralizedLeadTimeScaler,
                      base_squared_error_in_hours=18.0,
                      asymptotic_squared_error_in_hours=240.0,
                      asymptotic_norm=0.04,
                      norm_transition_timescale_in_hours=36.0,
                      norm_transition_power=1.0,
                  ),
                  zero_lead,
              ],
              skipna=True,
              keep_weights_for_nans=True,
          )
      },
  )


def _add_to_training(config: fdl.Config, loss_weight: float) -> None:
  # process_observations: the fluxes as they are and in spectral space, as the
  # other targets.
  process = config.process_observations
  process_map = process.__arguments__[0]
  _, to_modal = process_map['modal_era5:precip']
  _, identity = process_map['era5:precip']
  process.__arguments__[0] = process_map | {
      FLUX_DATA_KEY: (FLUX_DATA_KEY, identity),
      f'modal_{FLUX_DATA_KEY}': (FLUX_DATA_KEY, to_modal),
  }

  stages = config.train_schedule.stages
  [loss] = {id(s.loss): s.loss for s in stages}.values()
  flux_loss = _flux_loss_evaluator()
  loss.evaluators = loss.evaluators | {
      FLUX_DATA_KEY: flux_loss,
      f'modal_{FLUX_DATA_KEY}': flux_loss,
  }
  loss.evaluator_weights = loss.evaluator_weights | {
      FLUX_DATA_KEY: loss_weight,
      f'modal_{FLUX_DATA_KEY}': loss_weight,
  }
  for stage in stages:
    stage.inputs_spec = stage.inputs_spec | {
        FLUX_DATA_KEY: _flux_spec(stage.inputs_spec['era5:precip'])
    }
    stage.queries_spec = stage.queries_spec | {
        FLUX_DATA_KEY: _flux_spec(stage.queries_spec['era5:precip'])
    }


def _add_to_evaluation(config: fdl.Config) -> None:
  """Adds the fluxes' RMSE at the lead times of the pressure-level RMSEs."""
  for schema in config.eval_schedule.stages:
    pressure = schema.metrics_evaluator.evaluators['era5:pressure']
    metrics, aggregators = {}, {}
    for key, aggregator in pressure.aggregators.items():
      if match := re.fullmatch(r'rmse_P\d+_(\d+h)', key):
        name = f'rmse_{match.group(1)}'
        metrics[name] = fdl.Config(deterministic_metrics.RMSE)
        aggregators[name] = aggregator  # area weighted, at that lead time
    pressure_spec = schema.inputs_spec['era5:pressure']
    [timedelta, _] = pressure_spec['geopotential'].coordinates
    grid = fdl.Config(coordinates.LonLatGrid.TL63)
    schema.inputs_spec = schema.inputs_spec | {
        FLUX_DATA_KEY: {
            k: fdl.Config(cx.CartesianProduct, [timedelta, grid])
            for k in FLUX_VARS
        } | {'time': pressure_spec['time']}
    }
    schema.queries_spec = schema.queries_spec | {
        FLUX_DATA_KEY: {
            k: fdl.Config(cx.CartesianProduct, [fdl.Config(cx.Scalar), grid])
            for k in FLUX_VARS
        }
    }
    schema.metrics_evaluator.evaluators = (
        schema.metrics_evaluator.evaluators
        | {
            FLUX_DATA_KEY: (
                fdl.Config(
                    evaluators.Evaluator,
                    metrics=metrics,
                    aggregators=aggregators,
                )
            )
        }
    )


def add_flux_diagnostics(
    config: fdl.Config,
    flux_era5_path: str,
    loss_weight: float = 1.0,
    rng_seed: int | None = None,
    stop_gradient_inputs: bool = False,
) -> None:
  """Adds the learned flux diagnostics to the demo trainer `config`, in place.

  Args:
    config: the demo config's `RolloutTrainer`, as `demo_config.build_config`
      makes it.
    flux_era5_path: the ERA5 6-hour-mean flux store (see `open_flux_targets`).
    loss_weight: the flux loss's weight, in nodal and in spectral space each
      (the demo weighs the other targets' losses 1, precipitation's 2).
    rng_seed: seed of the head's initialization; defaults to one more than the
      model's, so the other parameters initialize as without the head.
    stop_gradient_inputs: stops the gradient at the head's input features, so
      the head's loss trains only the head.
  """
  model = config.model
  if rng_seed is None:
    [model_rngs] = {
        id(r): r for r in selectors.select(model, nnx.Rngs)
    }.values()
    rng_seed = model_rngs.__arguments__[0] + 1
  _add_to_model(model, rng_seed, stop_gradient_inputs)
  _add_to_training(config, loss_weight)
  _add_to_evaluation(config)
  config.data_loader.all_data = config.data_loader.all_data | {
      FLUX_DATA_KEY: fdl.Config(open_flux_targets, flux_era5_path)
  }


def is_flux_head_variable(path: tuple[Any, ...], variable: Any) -> bool:
  """An nnx filter selecting the flux head's variables, by their path."""
  del variable  # unused
  return FLUX_DATA_KEY in path or FLUX_HEAD_KEY in path


# the variables training checkpoints save, as `params` and `non_params`
PERSISTENT = nnx.Not(nnx.Any(typing.SimulationVariable, typing.DynamicInput))
_CORE = nnx.All(PERSISTENT, nnx.Not(is_flux_head_variable))


def copy_core(source: nnx.Module, target: nnx.Module) -> None:
  """Sets every persistent variable of `target` but the flux head's from `source`.

  Args:
    source: the model without the flux head.
    target: the same model with it (`add_flux_diagnostics`).

  Raises:
    ValueError: `source` does not have exactly `target`'s variables outside the
      head, with the same types and shapes.
  """
  loaded = dict(nnx.to_flat_state(nnx.state(source, PERSISTENT)))
  current = dict(nnx.to_flat_state(nnx.state(target, _CORE)))
  if set(loaded) != set(current):
    show = lambda paths: sorted('/'.join(map(str, p)) for p in paths)
    raise ValueError(
        'the checkpoint is not of the model without the flux head: only in'
        f' the checkpoint {show(set(loaded) - set(current))}, only in the'
        f' model {show(set(current) - set(loaded))}'
    )

  def struct(variable):
    leaves, treedef = jax.tree.flatten(variable.get_value())
    return type(variable), treedef, [np.shape(x) for x in leaves]

  for path, variable in current.items():
    if struct(loaded[path]) != struct(variable):
      raise ValueError(
          f'{"/".join(map(str, path))}: {loaded[path]!r} in the checkpoint,'
          f' {variable!r} in the model'
      )
  values = nnx.to_pure_dict(nnx.state(source, PERSISTENT))
  like = nnx.to_pure_dict(nnx.state(target, _CORE))
  nnx.update(target, parallelism.shard_like(values, like))


@dataclasses.dataclass
class LoadFrozenCore(model_calibrators.ModelCalibrator):
  """Sets all but the flux head from a training checkpoint (`copy_core`).

  The parameters are the checkpoint's EMA parameters, as scoring and free runs
  use them.

  Attributes:
    checkpoints_dir: the source run's `checkpoints/` directory; its model is
      this one without the flux head.
    step: the checkpoint's step.
  """

  checkpoints_dir: str
  step: int

  def __call__(self, model, data_loader, train_schedule):
    del data_loader, train_schedule  # unused
    source = training_checkpointing.model_from_training_checkpoint(
        self.checkpoints_dir,
        step=self.step,
        use_ema_params=True,
        mesh=model.mesh,
    )
    copy_core(source, model)
    return model


def freeze_all_but_flux_heads(
    config: fdl.Config, checkpoints_dir: str, step: int
) -> None:
  """Trains only the flux head, on a frozen model from a checkpoint, in place.

  Args:
    config: the demo trainer `config` with the flux head added
      (`add_flux_diagnostics`, best with `stop_gradient_inputs=True`).
    checkpoints_dir: the frozen model's run's `checkpoints/` directory; the
      model is `config`'s without the flux head.
    step: the checkpoint's step.
  """
  if FLUX_HEAD_KEY not in config.model.tendency_diagnostics:
    raise ValueError('add the flux head first (add_flux_diagnostics)')
  config.trainable_parameters_filter = is_flux_head_variable
  calibrators = list(config.calibration_modules)
  [stats] = [
      c
      for c in calibrators
      if fdl.get_callable(c) is model_calibrators.CollectNormalizationStats
  ]
  # only the head's statistics; the others are the checkpoint's
  stats.component_key = f'operators.{FLUX_DATA_KEY}'
  stats.skip_initialized = True
  calibrators.insert(
      calibrators.index(stats),
      fdl.Config(LoadFrozenCore, checkpoints_dir=checkpoints_dir, step=step),
  )
  config.calibration_modules = calibrators
