"""Runs a demo-config or neuralgcm.plus training checkpoint (EMA weights), or Google's released NeuralGCM, freely for a
year from ERA5, forced by ERA5's observed sea surface, or Google's released v2 coupled NeuralGCM with its own ocean,
to test its stability; and logs it to Weights & Biases as an inference run.

  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --checkpoints-dir DIR --step STEP [--group NAME]
      [--model-config CONFIG.json] [--allow-model-config-mismatch]
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --plus-checkpoints-dir DIR --step STEP [--group NAME]
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --released CKPT.pkl
  python ai2/scripts/atmosphere/free_run.py OUTPUT_DIR --released-v2 CKPT_DIR [--initial-conditions-cache DIR|none]
      [--v2-spectral-precision highest|dinosaur_default]
      [--name NAME] [--start 2020-01-01T00] [--days 366] [--seeds 0,1,2,3,4,5] [--chunk-days 61] [--no-resume]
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

Google's released v2 model (`--released-v2`, an Orbax checkpoint directory such as
gs://neuralgcm/models/v2.0_coupled_atm_ocean_1_4_deg; `ngcm_tools.scoring.released_v2`) is a coupled
ocean-atmosphere model on TL127 that takes no forcings: it assimilates ARCO ERA5 regridded to TL127 at `--start`
(cached per time in `--initial-conditions-cache`), its ocean predicts sea surface temperature and sea ice, and it is
observed on TL63 by its own operators (`free_run.CoupledV2Runner`). Its spectral transforms run at
`--v2-spectral-precision` on GPUs (default highest, as Google's v1 models need).

Each seed's progress (the model's state after each chunk, and its diagnostics so far) is saved to
OUTPUT_DIR/seed{N}/progress.pkl (`free_run.SeedCheckpoints`): run again with the same arguments, as a preempted beaker
job is, the script carries each seed on from its last chunk, and does not rerun seeds that have ended or ERA5's
diagnostics once written; arguments that change the run (model, start, days, chunk days) are refused against saved
progress. --no-resume neither saves nor reads it.

Written to OUTPUT_DIR (local or gs://): `seed{N}/timeseries.nc` (6-hourly area-weighted global means of T850, Z500,
6 h precipitation and, where the model has it, 2 m temperature; the mean 850 hPa zonal wind over 5S-5N, 160-250E;
whether each output was finite; and for the v2 model the mean sea surface temperature over the ocean and each
hemisphere's sea ice area and extent, on the TL63 points that are ocean in both ERA5 and the model),
`seed{N}/monthly_maps.nc` (monthly means of T850, Z500, U850 and precipitation, and for the v2 model sea surface
temperature and sea ice cover, over the finite outputs), the same of ERA5 at the same times in `era5/`, and
`summary.json` (per seed, the hours run and the first hour not finite, null if
none), rewritten as each seed ends.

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

from etils import epath
import jax
import numpy as np
from ngcm_tools import free_run
from ngcm_tools import jobs
from ngcm_tools import provenance
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import model_config_check
from ngcm_tools.scoring import plus_forecasts
from ngcm_tools.scoring import released_v2
from ngcm_tools.scoring import wandb_logging
import pandas as pd
import xarray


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


def _written_era5_series(
    path: str,
    start: pd.Timestamp,
    steps: int,
    names: tuple[str, ...],
    resume: bool,
) -> xarray.Dataset | None:
  """ERA5's time series as an earlier job of this run wrote it to `path`, if `resume` and it has the run's times and
  fields."""
  if not resume or not epath.Path(path).exists():
    return None
  written = jobs.read_netcdf(path)
  times = free_run.output_times(start, steps)
  if not np.array_equal(written.time.values, times.values) or not all(
      name in written for name in names if name in free_run.SERIES_FIELDS
  ):
    return None
  return written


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
  model.add_argument(
      '--released-v2',
      help=(
          "an Orbax checkpoint directory of Google's released v2 coupled"
          f' NeuralGCM, e.g. {released_v2.DEFAULT_CHECKPOINT}'
      ),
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
      '--initial-conditions-cache',
      default=released_v2.INITIAL_CONDITIONS_CACHE,
      help=(
          "where the v2 model's TL127 initial conditions are cached, local or"
          " gs://; 'none' for no cache (with --released-v2)"
      ),
  )
  parser.add_argument(
      '--v2-spectral-precision',
      default='highest',
      choices=tuple(released_v2.SPECTRAL_PRECISIONS),
      help=(
          "dinosaur's float32 matmul algorithm for the v2 model's spectral"
          ' transforms (with --released-v2)'
      ),
  )
  parser.add_argument(
      '--no-resume',
      action='store_true',
      help="neither save each seed's progress nor carry on from it",
  )
  parser.add_argument(
      '--matmul-precision',
      default='highest',
      choices=('default', 'high', 'highest'),
      help="jax's float32 matmul precision (jax_default_matmul_precision)",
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
  released = args.released or args.released_v2
  if released and args.step is not None:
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
  ocean = None
  if args.released_v2:
    runner = free_run.v2_runner(
        released_v2.load_model(args.released_v2, args.v2_spectral_precision),
        data,
        released_v2.InitialConditions(
            None
            if args.initial_conditions_cache == 'none'
            else args.initial_conditions_cache
        ),
        start,
    )
    # ERA5's ocean is compared with the model's on the points both have
    ocean = runner.ocean(start)
    name = (
        args.name
        or 'google-' + pathlib.PurePath(args.released_v2.rstrip('/')).name
    )
    model_config_source = model_config_outcome = None
  elif args.released:
    runner = free_run.released_runner(
        forecasts.load_released_model(args.released),
        data,
        free_run.sea_surface(data, start, steps),
    )
    name = args.name or 'google-' + pathlib.PurePath(args.released).stem
    model_config_source = model_config_outcome = None
  elif args.plus_checkpoints_dir:
    runner, _ = free_run.plus_runner(args.plus_checkpoints_dir, args.step, data)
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
          'released_v2'
          if args.released_v2
          else 'released'
          if args.released
          else 'plus_checkpoint'
          if args.plus_checkpoints_dir
          else 'training_checkpoint'
      ),
      'checkpoint_path': released or checkpoints_dir,
      'step': args.step,
      'model_config_source': model_config_source,
      'model_config_check': model_config_outcome,
      'use_ema': not released,
      'training_run_id': training_run_id,
      'start': start.isoformat(),
      'days': args.days,
      'seeds': args.seeds,
      'chunk_days': args.chunk_days,
      'matmul_precision': args.matmul_precision,
      'v2_spectral_precision': (
          args.v2_spectral_precision if args.released_v2 else None
      ),
      'initial_conditions_cache': (
          args.initial_conditions_cache if args.released_v2 else None
      ),
      'resume': not args.no_resume,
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

  checkpoints = (
      None
      if args.no_resume
      else free_run.SeedCheckpoints(
          output_dir,
          {
              key: config[key]
              for key in (
                  'model',
                  'checkpoint_path',
                  'step',
                  'start',
                  'days',
                  'chunk_days',
              )
          },
      )
  )
  outcomes, series = [], {}
  longitude, latitude = (
      data.pressure.longitude.values,
      data.pressure.latitude.values,
  )
  for seed in args.seeds:
    diagnostics = free_run.Diagnostics(longitude, latitude, runner.names)
    outcome = free_run.run_seed(
        runner,
        start,
        seed,
        steps,
        chunk_steps,
        diagnostics,
        on_chunk=free_run.log_seed_progress(seed),
        checkpoints=checkpoints,
    )
    outcomes.append(outcome)
    series[f'seed{seed}'] = diagnostics.series()
    jobs.write_netcdf(
        series[f'seed{seed}'], f'{output_dir}/seed{seed}/timeseries.nc'
    )
    jobs.write_netcdf(
        diagnostics.monthly_maps(), f'{output_dir}/seed{seed}/monthly_maps.nc'
    )
    jobs.write_text(
        json.dumps(free_run.summary(config, outcomes), indent=1, default=str),
        f'{output_dir}/summary.json',
    )
    logging.info('seed %d: %s', seed, outcome)

  # ERA5's fields where the model has them, its atmosphere's in any case
  era5_names = free_run.ATMOSPHERE_FIELDS + tuple(
      name for name in runner.names if name in free_run.OCEAN_FIELDS
  )
  era5_series_path = f'{output_dir}/era5/timeseries.nc'
  written = _written_era5_series(
      era5_series_path, start, steps, era5_names, checkpoints is not None
  )
  if written is not None:
    logging.info('ERA5 diagnostics already written to %s', era5_series_path)
    series['era5'] = written
  else:
    era5 = free_run.era5_diagnostics(
        data, start, steps, chunk_steps, era5_names, ocean
    )
    series['era5'] = era5.series()
    # the maps first: the series' presence marks both written
    jobs.write_netcdf(era5.monthly_maps(), f'{output_dir}/era5/monthly_maps.nc')
    jobs.write_netcdf(series['era5'], era5_series_path)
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
      reference=bool(released),
      source_problems=source_problems,
  ) as run:
    free_run.log_to_wandb(run, outcomes, series)
    logging.info('logged to %s', run.url)


if __name__ == '__main__':
  main()
