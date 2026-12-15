"""Runs a demo-config training checkpoint (EMA weights), or Google's released NeuralGCM, freely for a year from ERA5,
forced by ERA5's observed sea surface, to test its stability; and logs it to Weights & Biases as an inference run.

  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --checkpoints-dir DIR --step STEP [--group NAME]
      [--model-config CONFIG.json] [--allow-model-config-mismatch] [--save-state-before-failure DAYS]
      [--damping-timescale-minutes M [--damping-order P] [--damping-cutoff C] [--damping-top-levels N]
       [--damping-target state|tendency]] [--track-state] [--fluxes FLUX_STORE [--daily-flux-maps SEEDS]]
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --released CKPT.pkl
      [--name NAME] [--start 2020-01-01T00] [--days 366] [--seeds 0,1,2,3,4,5] [--chunk-days 61]
      [--wandb-entity ENTITY --wandb-project PROJECT] [--allow-unreproducible | --no-wandb]

Each seed's run (`ngcm_tools.free_run`) assimilates ERA5 at `--start` and advances 6 h at a time, given ERA5's
6-hourly sea surface temperature and sea ice (NaN over land for a training checkpoint, as the trainer reads them;
nearest-filled for the released model, as Google's demo fills them), to `--days` or to the first 6-hourly output
that is not finite, whichever is first. Every field the model is observed in (all 37 pressure levels) is checked at
every output. The model runs `--chunk-days` per jitted call, carrying its state, with float32 matmuls at
`--matmul-precision` (default highest). The model is built and checked as score_checkpoint.py builds it (`--model-config`,
`--allow-model-config-mismatch`).

Written to OUTPUT_DIR (local or gs://): `seed{N}/timeseries.nc` (6-hourly area-weighted global means of T850, Z500,
6 h precipitation and, where the model has it, 2 m temperature; the mean 850 hPa zonal wind over 5S-5N, 160-250E;
and whether each output was finite), `seed{N}/monthly_maps.nc` (monthly means of T850, Z500, U850 and precipitation
over the finite outputs), the same of ERA5 at the same times in `era5/`, and `summary.json` (per seed, the hours run
and the first hour not finite, null if none), rewritten as each seed ends.

With --save-state-before-failure DAYS (training checkpoints only), each seed that goes non-finite also writes
`seed{N}/pre_failure.nc`: its last DAYS of 6-hourly outputs up to and including the first that is not finite, with
every field it is observed in (geopotential, temperature, winds and specific humidity on all 37 pressure levels,
2 m temperature, 6 h precipitation) and its modal prognostics (`modal_*`, on its sigma levels, in its spectral
layout). The window is kept on the host, about 10 MB per output at TL63; the model's outputs grow by the same on the
device, per output of a chunk.

With --damping-timescale-minutes M (training checkpoints only), the model damps its smallest scales more than it was
trained with (`ngcm_tools.damping`): an exponential filter of timescale M at the highest total wavenumber, order
--damping-order (default 4) and cutoff --damping-cutoff (default 0), on every sigma level or, with
--damping-top-levels N, on the top N only. With --damping-target state (the default) it joins the dycore's modal filter,
after every dycore step; with tendency, the learned physics' filter of its tendencies, once per parameterization step. The learned parameters are unchanged; the config and
summary.json record the damping as `damping`.

With --fluxes FLUX_STORE (training checkpoints of a model with learned flux diagnostics, `ngcm_tools.flux_diagnostics`,
only), the run also observes the model's 6-hour-mean surface and top-of-atmosphere fluxes (DSWRFsfc, DLWRFsfc,
USWRFsfc, ULWRFsfc, USWRFtoa, ULWRFtoa, LHTFLsfc, SHTFLsfc; W m-2, each the mean over the 6 h ending at its output,
positive downward for the D* fluxes and upward for the rest) and adds them to `timeseries.nc` (global means) and
`monthly_maps.nc`, of each seed and of ERA5, ERA5's derived from FLUX_STORE, the training run's `flux_era5_path`, as the
model was trained on them. The fluxes do not count towards a seed's survival, which is judged on the same fields as
without them. With --daily-flux-maps SEEDS, those seeds also write `seed{N}/daily_flux_maps.nc`, and ERA5
`era5/daily_flux_maps.nc`: the fluxes' daily-mean maps, each day from its 06 UTC output to the next day's 00 UTC one,
about 100 MB per year.

With --track-state (training checkpoints only), each seed also writes `seed{N}/track.nc`, survived or not: at every
6-hourly output to the last checked, its grid-scale (l >= 42) divergence by sigma level, total wavenumber and, at
sigma level 0, on the grid and in the equatorial band; its temperature's global and zonal means on every sigma level
and on ERA5's pressure levels; and daily temperature maps at four sigma levels (`ngcm_tools.free_run.StateTrack`),
about 80 MB per seed-year. `era5/track.nc` holds ERA5's pressure-level temperature means at the same times.

The wandb run (job type inference; in a beaker job, noted with the experiment's page) is named and grouped as
score_checkpoint.py's, keeps each seed's `days_finite/seed{N}` and their `min_days_finite` in its summary, and logs
the time series against the 6-hourly step: `inference/seed{N}/weighted_mean/<field>` and, for ERA5,
`inference/era5/weighted_mean/<field>`. It refuses to start from uncommitted or unpushed source unless
--allow-unreproducible. --no-wandb writes only the files.
"""

import argparse
import json
import logging
import os
import pathlib

import jax
from ngcm_tools import damping
from ngcm_tools import free_run
from ngcm_tools import jobs
from ngcm_tools import provenance
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import model_config_check
from ngcm_tools.scoring import wandb_logging
import pandas as pd


def _seeds(text: str) -> list[int]:
  seeds = [int(value) for value in text.split(',') if value.strip()]
  if not seeds or len(set(seeds)) != len(seeds):
    raise argparse.ArgumentTypeError(
        f'give distinct comma-separated seeds, got {text!r}'
    )
  return seeds


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      'output_dir', help='where the outputs are written, local or gs://'
  )
  model = parser.add_mutually_exclusive_group(required=True)
  model.add_argument(
      '--checkpoints-dir',
      help="a demo-config training run's checkpoints directory",
  )
  model.add_argument(
      '--released', help="a pickled checkpoint of Google's released NeuralGCM"
  )
  parser.add_argument(
      '--step',
      type=int,
      help='the training step to run (with --checkpoints-dir)',
  )
  parser.add_argument(
      '--model-config',
      help=(
          'a JSON model config to restore into if the run has lost its own'
          ' (with --checkpoints-dir); default the stored demo config'
      ),
  )
  parser.add_argument(
      '--allow-model-config-mismatch',
      action='store_true',
      help=(
          'restore into the fallback model config even if it differs from the'
          " training run's model on wandb, or that cannot be checked"
      ),
  )
  parser.add_argument(
      '--group', help="the wandb group: the training run's name"
  )
  parser.add_argument('--name', help="the run's wandb name")
  parser.add_argument(
      '--start',
      type=pd.Timestamp,
      default=pd.Timestamp('2020-01-01T00'),
      help='the start time (ERA5 is assimilated then)',
  )
  parser.add_argument(
      '--days', type=int, default=366, help='the days each seed runs at most'
  )
  parser.add_argument(
      '--seeds',
      type=_seeds,
      default=_seeds('0,1,2,3,4,5'),
      help='comma-separated seeds, one run each',
  )
  parser.add_argument(
      '--chunk-days',
      type=int,
      default=61,
      help='the days run per jitted call',
  )
  parser.add_argument(
      '--matmul-precision',
      default='highest',
      choices=('default', 'high', 'highest'),
      help="jax's float32 matmul precision (jax_default_matmul_precision)",
  )
  parser.add_argument(
      '--save-state-before-failure',
      type=float,
      default=0,
      metavar='DAYS',
      help=(
          "write each failing seed's last DAYS of full outputs to"
          ' seed{N}/pre_failure.nc (with --checkpoints-dir); default off'
      ),
  )
  damping.add_arguments(parser)
  parser.add_argument(
      '--track-state',
      action='store_true',
      help=(
          "write each seed's grid-scale divergence and temperature means at"
          ' every output to seed{N}/track.nc (with --checkpoints-dir)'
      ),
  )
  parser.add_argument(
      '--fluxes',
      metavar='FLUX_STORE',
      help=(
          "observe the model's learned flux diagnostics and write them, with"
          " ERA5's from this 6-hour-mean flux store (the training run's"
          ' flux_era5_path; with --checkpoints-dir)'
      ),
  )
  parser.add_argument(
      '--daily-flux-maps',
      type=_seeds,
      default=[],
      metavar='SEEDS',
      help=(
          'comma-separated seeds whose daily-mean flux maps are written, with'
          " ERA5's (with --fluxes)"
      ),
  )
  parser.add_argument(
      '--wandb-entity', help='wandb user or team; default WANDB_ENTITY'
  )
  parser.add_argument(
      '--wandb-project', help='wandb project; default WANDB_PROJECT'
  )
  parser.add_argument(
      '--allow-unreproducible',
      action='store_true',
      help='start even if the source is uncommitted, unpushed or off its pins',
  )
  parser.add_argument(
      '--no-wandb',
      action='store_true',
      help='write the outputs without logging them to wandb',
  )
  args = parser.parse_args()
  if args.checkpoints_dir and args.step is None:
    parser.error('--checkpoints-dir needs --step')
  if args.released and (
      args.step is not None
      or args.model_config
      or args.allow_model_config_mismatch
  ):
    parser.error(
        '--step, --model-config and --allow-model-config-mismatch are for'
        ' --checkpoints-dir'
    )
  if args.days < 1 or args.chunk_days < 1:
    parser.error('--days and --chunk-days must be at least 1')
  recent_steps = round(
      args.save_state_before_failure * 24 / free_run.OUTPUT_HOURS
  )
  if args.save_state_before_failure < 0 or (
      args.save_state_before_failure and recent_steps < 1
  ):
    parser.error('--save-state-before-failure must be at least 6 h')
  if recent_steps and args.released:
    parser.error('--save-state-before-failure is for --checkpoints-dir')
  damping_spec = damping.spec_from_args(parser, args)
  if damping_spec and args.released:
    parser.error('--damping-timescale-minutes is for --checkpoints-dir')
  if args.track_state and args.released:
    parser.error('--track-state is for --checkpoints-dir')
  if args.fluxes and args.released:
    parser.error('--fluxes is for --checkpoints-dir')
  if args.daily_flux_maps and not args.fluxes:
    parser.error('--daily-flux-maps needs --fluxes')
  if set(args.daily_flux_maps) - set(args.seeds):
    parser.error('--daily-flux-maps must be among --seeds')

  jobs.log_progress()
  jax.config.update('jax_default_matmul_precision', args.matmul_precision)
  entity = args.wandb_entity or os.environ.get('WANDB_ENTITY')
  project = args.wandb_project or os.environ.get('WANDB_PROJECT')
  sources, source_problems = provenance.source_record(
      args.allow_unreproducible or args.no_wandb
  )
  training_run_id = (
      jobs.training_run_id(args.checkpoints_dir)
      if args.checkpoints_dir
      else None
  )
  group = (
      jobs.wandb_group(args, training_run_id, entity, project)
      if not args.no_wandb
      else args.group
  )
  output_dir = args.output_dir.rstrip('/')
  start = args.start
  steps = args.days * 24 // free_run.OUTPUT_HOURS
  chunk_steps = args.chunk_days * 24 // free_run.OUTPUT_HOURS

  data = forecasts.Era5()
  surface = free_run.sea_surface(data, start, steps)
  era5_fluxes = (
      free_run.open_era5_fluxes(args.fluxes, data) if args.fluxes else None
  )
  if args.released:
    runner = free_run.released_runner(
        forecasts.load_released_model(args.released), data, surface
    )
    name = args.name or 'google-' + pathlib.PurePath(args.released).stem
    model_config_source = model_config_outcome = None
  else:
    check_fallback = model_config_check.FallbackCheck(
        entity,
        project,
        training_run_id,
        allow_mismatch=args.allow_model_config_mismatch,
    )
    model, model_config_source, model_config_outcome = (
        forecasts.model_from_training_checkpoint(
            args.checkpoints_dir, args.step, check_fallback, args.model_config
        )
    )
    if damping_spec is not None:
      damping.add_damping(model, damping_spec)
    runner = free_run.training_runner(
        model,
        data,
        surface,
        full_outputs=bool(recent_steps),
        track_state=args.track_state,
        fluxes=bool(args.fluxes),
    )
    name = (
        args.name
        or f'{group or pathlib.PurePath(args.checkpoints_dir.rstrip("/")).parent.name}-step{args.step}'
    )
  config = {
      'model': 'released' if args.released else 'training_checkpoint',
      'checkpoint_path': args.released or args.checkpoints_dir,
      'step': args.step,
      'model_config_source': model_config_source,
      'model_config_check': model_config_outcome,
      'use_ema': not args.released,
      'training_run_id': training_run_id,
      'start': start.isoformat(),
      'days': args.days,
      'seeds': args.seeds,
      'chunk_days': args.chunk_days,
      'matmul_precision': args.matmul_precision,
      'save_state_before_failure_days': args.save_state_before_failure,
      'damping': damping_spec.to_json() if damping_spec else None,
      'track_state': args.track_state,
      'flux_store': args.fluxes,
      'daily_flux_map_seeds': args.daily_flux_maps,
      'fields': list(runner.names),
      'experiment_dir': output_dir,
      'sources': sources,
  }
  print(
      json.dumps(
          {**config, 'name': name, 'group': group}, indent=1, default=str
      ),
      flush=True,
  )

  outcomes, series = [], {}
  longitude, latitude = (
      data.pressure.longitude.values,
      data.pressure.latitude.values,
  )
  for seed in args.seeds:
    diagnostics = free_run.Diagnostics(
        longitude,
        latitude,
        runner.names,
        daily_names=(
            free_run.FLUX_FIELDS if seed in args.daily_flux_maps else ()
        ),
    )
    recent = free_run.RecentOutputs(recent_steps) if recent_steps else None
    track = free_run.StateTrack() if args.track_state else None
    outcome = free_run.run_seed(
        runner,
        start,
        seed,
        steps,
        chunk_steps,
        diagnostics,
        on_chunk=free_run.log_seed_progress(seed),
        recent=recent,
        track=track,
    )
    outcomes.append(outcome)
    if recent is not None and outcome.first_non_finite_hour is not None:
      pre_failure = recent.dataset(longitude, latitude)
      pre_failure.attrs.update(
          seed=seed,
          start=start.isoformat(),
          first_non_finite_hour=outcome.first_non_finite_hour,
      )
      jobs.write_netcdf(pre_failure, f'{output_dir}/seed{seed}/pre_failure.nc')
    if track is not None:
      jobs.write_netcdf(
          track.dataset(longitude, latitude),
          f'{output_dir}/seed{seed}/track.nc',
      )
    series[f'seed{seed}'] = diagnostics.series()
    jobs.write_netcdf(
        series[f'seed{seed}'], f'{output_dir}/seed{seed}/timeseries.nc'
    )
    jobs.write_netcdf(
        diagnostics.monthly_maps(), f'{output_dir}/seed{seed}/monthly_maps.nc'
    )
    if diagnostics.daily_names:
      jobs.write_netcdf(
          diagnostics.daily_maps(),
          f'{output_dir}/seed{seed}/daily_flux_maps.nc',
      )
    jobs.write_text(
        json.dumps(free_run.summary(config, outcomes), indent=1, default=str),
        f'{output_dir}/summary.json',
    )
    logging.info('seed %d: %s', seed, outcome)

  era5 = free_run.era5_diagnostics(
      data,
      start,
      steps,
      chunk_steps,
      fluxes=era5_fluxes,
      daily_fluxes=bool(args.daily_flux_maps),
  )
  series['era5'] = era5.series()
  jobs.write_netcdf(series['era5'], f'{output_dir}/era5/timeseries.nc')
  jobs.write_netcdf(era5.monthly_maps(), f'{output_dir}/era5/monthly_maps.nc')
  if args.daily_flux_maps:
    jobs.write_netcdf(
        era5.daily_maps(), f'{output_dir}/era5/daily_flux_maps.nc'
    )
  if args.track_state:
    jobs.write_netcdf(
        free_run.era5_temperature_track(data, start, steps, chunk_steps),
        f'{output_dir}/era5/track.nc',
    )
  logging.info('wrote %s', output_dir)
  if args.no_wandb:
    return
  with wandb_logging.start_run(
      entity=entity,
      project=project,
      name=name,
      group=group,
      config=config,
      output_dir=output_dir,
      reference=bool(args.released),
      source_problems=source_problems,
  ) as run:
    free_run.log_to_wandb(run, outcomes, series)
    logging.info('logged to %s', run.url)


if __name__ == '__main__':
  main()
