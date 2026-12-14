"""neuralgcm's TL63 demo atmosphere trainer on our ERA5 stores, with overrides.

`build_config` is `neuralgcm.training.ngcm_2_0.demo_hybrid_atmosphere_config.
get_config` on `era5.STORES`, with any of `get_config`'s keyword arguments
overridden and these extra keys (`EXTRA_KEYS`):

  lr_warmup_steps       a linear warmup from 0 to `learning_rate` over that
                        many steps ahead of the demo's schedule, as Kochkov et
                        al. 2024 (arXiv:2311.07222, sec. 7.1) do, keeping the
                        decay's start step.
  grad_clip_norm        clips the gradients to that global norm before Adam
                        (the demo config does not clip), keeping Adam's state
                        so a run can switch it on when resuming from a
                        checkpoint (`optimizers.scale_by_adam_with_clipping`).
  muon_learning_rate    trains with Muon instead of Adam (`optimizers.muon`):
                        Muon for the dense and convolution kernels at that peak
                        rate, Adam with the demo's settings for the other
                        parameters at `learning_rate`, both on the demo's
                        schedule (with any warmup). Muon's state is not Adam's,
                        so a run uses it from its first step.
  lr_final_decay_steps  [START, END]: keeps the schedule above (with any warmup,
                        for Muon's rate and Adam's alike) to step START, then
                        decays it linearly to 0 at step END, and keeps it at 0
                        after (`optimizers.with_final_linear_decay`). The
                        optimizer's state is unchanged, so a run can switch it
                        on when resuming from a checkpoint.
  flux_era5_path        also trains the model to predict 6-hour-mean surface
                        and top-of-atmosphere fluxes, with targets from the
                        ERA5 flux store at that path
                        (`flux_diagnostics.add_flux_diagnostics`). Without it
                        the config is the demo's.
  flux_loss_weight      the flux loss's weight, in nodal and in spectral space
                        each; needs flux_era5_path.
  frozen_core_checkpoint
                        [DIR, STEP]: trains only the flux heads (needs
                        flux_era5_path), on the model of training checkpoint
                        STEP in DIR (a run's checkpoints/ directory, of this
                        config without the fluxes), frozen: its EMA parameters
                        and other persistent variables are this model's, and
                        stay bitwise unchanged
                        (`flux_diagnostics.freeze_all_but_flux_heads`).
"""

import copy
from typing import Any

import fiddle as fdl
from fiddle import selectors
from neuralgcm.training.ngcm_2_0 import demo_hybrid_atmosphere_config as demo
from ngcm_tools import era5
from ngcm_tools import flux_diagnostics
from ngcm_tools import optimizers
import optax

# the overrides that are not `get_config`'s, with their defaults
EXTRA_KEYS = {
    'lr_warmup_steps': 0,
    'grad_clip_norm': None,
    'muon_learning_rate': None,
    'lr_final_decay_steps': None,
    'flux_era5_path': None,
    'flux_loss_weight': 1.0,
    'frozen_core_checkpoint': None,
}


def _as_config_value(value):
  return tuple(value) if isinstance(value, list) else value


def _add_lr_warmup(config: fdl.Config, warmup_steps: int) -> None:
  # The demo's schedule is optax.exponential_decay (constant to
  # transition_begin, then decaying). Make it the same schedule preceded by a
  # linear warmup; optax counts that schedule's transition_begin from the
  # warmup's end.
  [schedule] = selectors.select(config, optax.exponential_decay)
  peak, begin = schedule.init_value, schedule.transition_begin
  if warmup_steps > begin:
    raise ValueError(
        f'{warmup_steps=} must not exceed the decay start, {begin}'
    )
  fdl.update_callable(schedule, optax.warmup_exponential_decay_schedule)
  schedule.init_value = 0.0
  schedule.peak_value = peak
  schedule.warmup_steps = warmup_steps
  schedule.transition_begin = begin - warmup_steps


def _add_grad_clipping(config: fdl.Config, max_norm: float) -> None:
  [adam] = selectors.select(config, optax.scale_by_adam)
  fdl.update_callable(adam, optimizers.scale_by_adam_with_clipping)
  adam.max_norm = max_norm


def _use_muon(config: fdl.Config, muon_learning_rate: float) -> None:
  [chain] = selectors.select(config, optax.chain)
  [adam] = selectors.select(chain, optax.scale_by_adam)
  # the demo's schedule, or the warmup version _add_lr_warmup made of it
  [(schedule, peak)] = [
      (node, peak)
      for fn, peak in (
          (optax.exponential_decay, 'init_value'),
          (optax.warmup_exponential_decay_schedule, 'peak_value'),
      )
      for node in selectors.select(chain, fn)
  ]
  muon_schedule = copy.deepcopy(schedule)
  setattr(muon_schedule, peak, muon_learning_rate)
  config.optimization_config.optimizer = fdl.Config(
      optimizers.muon,
      learning_rate=muon_schedule,
      adam_learning_rate=schedule,
      b1=adam.b1,
      b2=adam.b2,
      eps=adam.eps,
  )


def _add_lr_final_decay(config: fdl.Config, start: int, end: int) -> None:
  # Runs after _add_lr_warmup and _use_muon, so it wraps the schedules they
  # leave: Adam's in the demo's chain, or both of Muon's.
  optimizer = config.optimization_config.optimizer
  holders = [
      (node, 'learning_rate')
      for node in selectors.select(
          optimizer, optax.scale_by_learning_rate, check_nonempty=False
      )
  ]
  holders += [
      (node, name)
      for node in selectors.select(
          optimizer, optimizers.muon, check_nonempty=False
      )
      for name in ('learning_rate', 'adam_learning_rate')
  ]
  if not holders:
    raise ValueError(f'found no learning-rate schedule to decay in {optimizer}')
  for node, name in holders:
    setattr(
        node,
        name,
        fdl.Config(
            optimizers.with_final_linear_decay,
            getattr(node, name),
            start=start,
            end=end,
        ),
    )


def split_overrides(
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
  """`get_config`'s keyword arguments, and the extra keys, from `overrides`.

  Lists become tuples. The extra keys come with their defaults
  (`EXTRA_KEYS`).

  Raises:
    ValueError: the overrides set the stores, or the extra keys conflict.
  """
  overrides = {k: _as_config_value(v) for k, v in overrides.items()}
  extras = {key: overrides.pop(key, value) for key, value in EXTRA_KEYS.items()}
  if (
      extras['grad_clip_norm'] is not None
      and extras['muon_learning_rate'] is not None
  ):
    raise ValueError(
        'grad_clip_norm clips inside Adam; it does not combine with'
        ' muon_learning_rate'
    )
  decay = extras['lr_final_decay_steps']
  if decay is not None and len(decay) != 2:
    raise ValueError(f'lr_final_decay_steps is [START, END], got {decay}')
  if (
      extras['flux_era5_path'] is None
      and extras['flux_loss_weight'] != EXTRA_KEYS['flux_loss_weight']
  ):
    raise ValueError('flux_loss_weight needs flux_era5_path')
  frozen = extras['frozen_core_checkpoint']
  if frozen is not None:
    if extras['flux_era5_path'] is None:
      raise ValueError('frozen_core_checkpoint needs flux_era5_path')
    if len(frozen) != 2:
      raise ValueError(f'frozen_core_checkpoint is [DIR, STEP], got {frozen}')
  if fixed := set(overrides) & set(era5.STORES):
    raise ValueError(f'{sorted(fixed)} are fixed to era5.STORES')
  return overrides, extras


def build_config(
    experiment_dir: str, overrides: dict[str, Any], extras: dict[str, Any]
) -> fdl.Config:
  """The demo config's trainer, with `overrides` and `extras` applied.

  Args:
    experiment_dir: the run's directory.
    overrides: `get_config`'s keyword arguments, as `split_overrides` gives
      them.
    extras: the extra keys, as `split_overrides` gives them.
  """
  config = demo.get_config.as_buildable(
      experiment_dir=experiment_dir, **era5.STORES, **overrides
  )
  if extras['lr_warmup_steps']:
    _add_lr_warmup(config, extras['lr_warmup_steps'])
  if extras['grad_clip_norm'] is not None:
    _add_grad_clipping(config, extras['grad_clip_norm'])
  if extras['muon_learning_rate'] is not None:
    _use_muon(config, extras['muon_learning_rate'])
  if extras['lr_final_decay_steps'] is not None:
    _add_lr_final_decay(config, *extras['lr_final_decay_steps'])
  frozen = extras['frozen_core_checkpoint']
  if extras['flux_era5_path'] is not None:
    flux_diagnostics.add_flux_diagnostics(
        config,
        extras['flux_era5_path'],
        loss_weight=extras['flux_loss_weight'],
        stop_gradient_inputs=frozen is not None,
    )
  if frozen is not None:
    checkpoints_dir, step = frozen
    flux_diagnostics.freeze_all_but_flux_heads(
        config, checkpoints_dir, int(step)
    )
  return config
