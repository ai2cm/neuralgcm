"""Runs a demo-config or neuralgcm.plus training checkpoint (EMA weights), or Google's released NeuralGCM, freely for a
year from ERA5, forced by ERA5's observed sea surface, to test its stability; and logs it to Weights & Biases as an
inference run.

  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --checkpoints-dir DIR --step STEP [--group NAME]
      [--model-config CONFIG.json] [--allow-model-config-mismatch]
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --plus-checkpoints-dir DIR --step STEP [--group NAME]
      [--fluxes FLUX_STORE [--daily-flux-maps SEEDS]]
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --released CKPT.pkl
      [--name NAME] [--start 2020-01-01T00] [--days 366] [--seeds 0,1,2,3,4,5] [--chunk-days 61]
      [--wandb-entity ENTITY --wandb-project PROJECT] [--allow-unreproducible | --no-wandb]

Each seed's run (`ngcm_tools.free_run`) assimilates ERA5 at `--start` and advances 6 h at a time, given ERA5's
6-hourly sea surface temperature and sea ice (NaN over land for a training checkpoint, as the trainer reads them;
nearest-filled for the released model, as Google's demo fills them), to `--days` or to the first 6-hourly output
that is not finite, whichever is first. Every field the model is observed in (all 37 pressure levels) is checked at
every output. The model runs `--chunk-days` per jitted call, carrying its state, with float32 matmuls at
`--matmul-precision` (default highest). The model is built and checked as score_checkpoint.py builds it (`--model-config`,
`--allow-model-config-mismatch`). A plus checkpoint is restored as score_checkpoint.py restores it
(`plus_forecasts.restore`) and run through plus's own API (`free_run.PlusCheckpointRunner`), observed by the same
queries, with its inputs and forcings read from the run's ERA5 stores, which must be the scorer's; its wandb group
defaults to the run's wandb name in its config.

Written to OUTPUT_DIR (local or gs://): `seed{N}/timeseries.nc` (6-hourly area-weighted global means of T850, Z500,
6 h precipitation and, where the model has it, 2 m temperature; the mean 850 hPa zonal wind over 5S-5N, 160-250E;
and whether each output was finite), `seed{N}/monthly_maps.nc` (monthly means of T850, Z500, U850 and precipitation
over the finite outputs), the same of ERA5 at the same times in `era5/`, and `summary.json` (per seed, the hours run
and the first hour not finite, null if none), rewritten as each seed ends.

With --fluxes FLUX_STORE (plus checkpoints of a model with a surface and top-of-atmosphere flux operator,
`era5:surface_and_toa_fluxes`, only), the run also observes the model's 6-hour-mean fluxes and saves them as the
flux-diagnostics demo models' free runs do (PR #69), under ACE2-ERA5's names and signs: DSWRFsfc and DLWRFsfc (ERA5's
surface solar and thermal radiation downwards), USWRFsfc and ULWRFsfc (downwards minus net), USWRFtoa (FLUX_STORE's
TOA incident solar radiation minus the predicted TOA net solar radiation), ULWRFtoa (minus the TOA net thermal
radiation), LHTFLsfc and SHTFLsfc (minus ERA5's latent and sensible heat fluxes); W m-2, each the mean over the 6 h
ending at its output, positive downward for the D* fluxes and upward for the rest. They go into `timeseries.nc`
(global means) and `monthly_maps.nc`, of each seed and of ERA5, ERA5's derived the same way from FLUX_STORE, which
must be the store the operator trained on. The fluxes do not count towards a seed's survival, which is judged on the
same fields as without them. With --daily-flux-maps SEEDS, those seeds also write `seed{N}/daily_flux_maps.nc`, and
ERA5 `era5/daily_flux_maps.nc`: the fluxes' daily-mean maps, each day from its 06 UTC output to the next day's 00 UTC
one, about 100 MB per year.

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
from ngcm_tools import free_run
from ngcm_tools import jobs
from ngcm_tools import provenance
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import model_config_check
from ngcm_tools.scoring import plus_forecasts
from ngcm_tools.scoring import wandb_logging
import pandas as pd


def _seeds(text: str) -> list[int]:
  seeds = [int(value) for value in text.split(',') if value.strip()]
  if not seeds or len(set(seeds)) != len(seeds):
    raise argparse.ArgumentTypeError(
        f'give distinct comma-separated seeds, got {text!r}'
    )
  return seeds


def _plus_group(checkpoints_dir: str) -> str:
  """The wandb name of the plus training run whose checkpoints are `checkpoints_dir`, from its config."""
  wandb_config = plus_forecasts.run_config(checkpoints_dir).wandb
  if wandb_config is None:
    raise ValueError(
        f'{checkpoints_dir} belongs to a run without wandb: give the training'
        " run's name with --group"
    )
  return wandb_config.name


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
      '--plus-checkpoints-dir',
      help="a neuralgcm.plus training run's checkpoints directory",
  )
  model.add_argument(
      '--released', help="a pickled checkpoint of Google's released NeuralGCM"
  )
  parser.add_argument(
      '--step',
      type=int,
      help=(
          'the training step to run (with --checkpoints-dir or'
          ' --plus-checkpoints-dir)'
      ),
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
      '--fluxes',
      metavar='FLUX_STORE',
      help=(
          "observe the model's surface and top-of-atmosphere fluxes and write"
          " them, with ERA5's from this 6-hour-mean flux store (the one the"
          ' flux operator trained on; with --plus-checkpoints-dir)'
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
  if (args.checkpoints_dir or args.plus_checkpoints_dir) and args.step is None:
    parser.error('--checkpoints-dir and --plus-checkpoints-dir need --step')
  if args.released and args.step is not None:
    parser.error('--step is for --checkpoints-dir and --plus-checkpoints-dir')
  if not args.checkpoints_dir and (
      args.model_config or args.allow_model_config_mismatch
  ):
    parser.error(
        '--model-config and --allow-model-config-mismatch are for'
        ' --checkpoints-dir'
    )
  if args.days < 1 or args.chunk_days < 1:
    parser.error('--days and --chunk-days must be at least 1')
  if args.fluxes and not args.plus_checkpoints_dir:
    parser.error('--fluxes is for --plus-checkpoints-dir')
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
  checkpoints_dir = args.checkpoints_dir or args.plus_checkpoints_dir
  training_run_id = (
      jobs.training_run_id(checkpoints_dir) if checkpoints_dir else None
  )
  if args.plus_checkpoints_dir:
    group = args.group or _plus_group(args.plus_checkpoints_dir)
  elif not args.no_wandb:
    group = jobs.wandb_group(args, training_run_id, entity, project)
  else:
    group = args.group
  output_dir = args.output_dir.rstrip('/')
  start = args.start
  steps = args.days * 24 // free_run.OUTPUT_HOURS
  chunk_steps = args.chunk_days * 24 // free_run.OUTPUT_HOURS

  data = forecasts.Era5()
  if args.released:
    runner = free_run.released_runner(
        forecasts.load_released_model(args.released),
        data,
        free_run.sea_surface(data, start, steps),
    )
    name = args.name or 'google-' + pathlib.PurePath(args.released).stem
    model_config_source = model_config_outcome = None
  elif args.plus_checkpoints_dir:
    runner, _ = free_run.plus_runner(
        args.plus_checkpoints_dir, args.step, data, flux_store=args.fluxes
    )
    name = args.name or f'{group}-step{args.step}'
    model_config_source = plus_forecasts.CONFIG_FILE
    model_config_outcome = None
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
    runner = free_run.training_runner(
        model, data, free_run.sea_surface(data, start, steps)
    )
    name = (
        args.name
        or f'{group or pathlib.PurePath(args.checkpoints_dir.rstrip("/")).parent.name}-step{args.step}'
    )
  config = {
      'model': (
          'released'
          if args.released
          else 'plus_checkpoint'
          if args.plus_checkpoints_dir
          else 'training_checkpoint'
      ),
      'checkpoint_path': args.released or checkpoints_dir,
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
    outcome = free_run.run_seed(
        runner,
        start,
        seed,
        steps,
        chunk_steps,
        diagnostics,
        on_chunk=free_run.log_seed_progress(seed),
    )
    outcomes.append(outcome)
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
      fluxes=(
          free_run.era5_fluxes(free_run.open_flux_store(args.fluxes, data))
          if args.fluxes
          else None
      ),
      daily_fluxes=bool(args.daily_flux_maps),
  )
  series['era5'] = era5.series()
  jobs.write_netcdf(series['era5'], f'{output_dir}/era5/timeseries.nc')
  jobs.write_netcdf(era5.monthly_maps(), f'{output_dir}/era5/monthly_maps.nc')
  if args.daily_flux_maps:
    jobs.write_netcdf(
        era5.daily_maps(), f'{output_dir}/era5/daily_flux_maps.nc'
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
