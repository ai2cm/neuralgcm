"""Scores a demo-config or neuralgcm.plus training checkpoint (EMA weights), or Google's released NeuralGCM (v1, or
the v2 coupled model), on 7-day forecasts against ERA5, and logs the scores to Weights & Biases as an inference run.

  python ai2/scripts/atmosphere/score_checkpoint.py OUTPUT_DIR --checkpoints-dir DIR --step STEP [--group NAME]
      [--model-config CONFIG.json] [--allow-model-config-mismatch]
  python ai2/scripts/atmosphere/score_checkpoint.py OUTPUT_DIR --plus-checkpoints-dir DIR --step STEP [--group NAME]
  python ai2/scripts/atmosphere/score_checkpoint.py OUTPUT_DIR --released CKPT.pkl
  python ai2/scripts/atmosphere/score_checkpoint.py OUTPUT_DIR --released-v2 CKPT_DIR
      [--initial-conditions-cache DIR|none] [--v2-spectral-precision highest|dinosaur_default]
      [--name NAME] [--n-starts 64] [--members 2] [--first K] [--start-dates ISO,ISO,...]
      [--wandb-entity ENTITY --wandb-project PROJECT] [--allow-unreproducible | --no-wandb]

The forecasts (`ngcm_tools.scoring.forecasts`) run from `--n-starts` start dates, every 11 days from
2024-01-03 alternating 00 and 12 UTC (`forecasts.eval_start_dates`), or from the `--start-dates` given, with
`--members` members each, with float32 matmuls at `--matmul-precision` (default highest: no TF32 on GPUs);
`--first K` scores only the first K start dates, for a quick check. A training checkpoint's model is built from
the config its run keeps beside its checkpoints; a run resumed on gs:// loses it, and its model is then built, with a
warning, from `--model-config` (a serialized fiddle model config, as in a run's `metadata/_ROOT_METADATA` under
`custom_metadata.fiddle_model_config`) or else from the demo config stored in the package
(`forecasts.model_config_source`). A config whose parameters do not fit the checkpoint's is refused. A fallback
config must also match the model the training run trained, as the run's record on wandb gives it (the trainer's fiddle
config, `ngcm_tools.scoring.model_config_check`): on a mismatch, or if the run keeps no wandb id or wandb cannot
give its record, scoring stops unless --allow-model-config-mismatch, and the outcome is recorded as the wandb
config's `model_config_check`. A plus training checkpoint's model is built from the `config.yaml` its run keeps
beside its checkpoints, with dinosaur's Fourier transforms as matmuls as its training ran them
(`ngcm_tools.scoring.plus_forecasts`). Google's released v2 model (an Orbax checkpoint directory such as
gs://neuralgcm/models/v2.0_coupled_atm_ocean_1_4_deg; `ngcm_tools.scoring.released_v2`) runs on TL127 without
forcings, its ocean predicted: it assimilates ARCO ERA5 regridded to TL127, each start's cached in
`--initial-conditions-cache` and read ahead while earlier starts run, and is observed on TL63 by its own operators,
so scored against the same ERA5 as every other model; its spectral transforms run at `--v2-spectral-precision` on
GPUs (default highest, as Google's v1 models need). The scores
(`ngcm_tools.scoring.metrics`) are written to OUTPUT_DIR (local or gs://): `skill.nc` (RMSE, ensemble-mean
RMSE, CRPS and global-mean bias by field and lead), `scores_per_start.nc` (the area means of each start date)
and `bias_maps.nc` (forecast minus ERA5 at days 1, 3 and 7).

The wandb run (`ngcm_tools.scoring.wandb_logging`, keyed as ACE's inference runs) is named NAME (default: the group and the step, or the
released checkpoint's file name) and grouped under the training run's name: `--group`, or else the name of the wandb
run whose id the training run directory (the parent of DIR) keeps, or for a plus run the wandb name in its config.
Google's released models (v1 and v2) are grouped as `google-released` and tagged `reference`. It refuses to start from uncommitted or unpushed source, or submodules off their pins
(`ngcm_tools.provenance`), unless --allow-unreproducible. The entity and project default to
WANDB_ENTITY and WANDB_PROJECT. --no-wandb writes only the files.
"""

import argparse
import json
import logging
import os
import pathlib
import tempfile
import time

from etils import epath
import jax
import numpy as np
from ngcm_tools import provenance
from ngcm_tools import tracking
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
from ngcm_tools.scoring import metrics
from ngcm_tools.scoring import model_config_check
from ngcm_tools.scoring import plus_forecasts
from ngcm_tools.scoring import released_v2
from ngcm_tools.scoring import wandb_logging
import pandas as pd
import wandb
import xarray

RELEASED_GROUP = 'google-released'


def _log_progress() -> None:
  logging.basicConfig(
      level=logging.INFO,
      format='%(asctime)s %(levelname)s %(name)s: %(message)s',
      force=True,
  )
  for name in (
      'absl',
      'orbax',
      'jax',
      'fsspec',
      'gcsfs',
      'google',
      'urllib3',
      'asyncio',
  ):
    logging.getLogger(name).setLevel(logging.WARNING)


def _write_netcdf(dataset: xarray.Dataset, path: str) -> None:
  """Writes `dataset` to `path`, local or gs://, through a local file."""
  with tempfile.TemporaryDirectory() as directory:
    local = pathlib.Path(directory, 'out.nc')
    dataset.to_netcdf(local)
    target = epath.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(local.read_bytes())


def _training_run_id(checkpoints_dir: str) -> str | None:
  """The wandb run id the training run directory (`checkpoints_dir`'s parent) keeps, if it keeps one."""
  path = epath.Path(checkpoints_dir.rstrip('/')).parent / tracking.RUN_ID_FILE
  return path.read_text().strip() if path.exists() else None


def _group(
    args: argparse.Namespace,
    training_run_id: str | None,
    entity: str,
    project: str,
) -> str:
  if args.group:
    return args.group
  if args.released or args.released_v2:
    return RELEASED_GROUP
  if args.plus_checkpoints_dir:
    wandb_config = plus_forecasts.run_config(args.plus_checkpoints_dir).wandb
    if wandb_config is None:
      raise ValueError(
          f'{args.plus_checkpoints_dir} belongs to a run without wandb: give'
          " the training run's name with --group"
      )
    return wandb_config.name
  if training_run_id is None:
    raise ValueError(
        f'{args.checkpoints_dir} keeps no wandb run id beside it: give the'
        " training run's name with --group"
    )
  return wandb.Api().run(f'{entity}/{project}/{training_run_id}').name


def _start_dates(args: argparse.Namespace) -> list[pd.Timestamp]:
  if args.start_dates:
    starts = [pd.Timestamp(value) for value in args.start_dates.split(',')]
  else:
    starts = forecasts.eval_start_dates(args.n_starts)
  return starts[: args.first]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      'output_dir', help='where the scores are written, local or gs://'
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
          'the training step to score (with --checkpoints-dir or'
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
      '--n-starts', type=int, default=64, help='the number of eval start dates'
  )
  parser.add_argument(
      '--start-dates',
      help='comma-separated start dates, in place of the eval set',
  )
  parser.add_argument(
      '--members', type=int, default=2, help='ensemble members per start date'
  )
  parser.add_argument(
      '--first',
      type=int,
      default=None,
      help='score only the first K start dates',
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
      '--matmul-precision',
      default='highest',
      choices=('default', 'high', 'highest'),
      help=(
          "jax's float32 matmul precision for every forecaster"
          ' (jax_default_matmul_precision)'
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
      help='write the scores without logging them to wandb',
  )
  args = parser.parse_args()
  training_checkpoints = args.checkpoints_dir or args.plus_checkpoints_dir
  if training_checkpoints and args.step is None:
    parser.error('--checkpoints-dir and --plus-checkpoints-dir need --step')
  released = args.released or args.released_v2
  if released and args.step is not None:
    parser.error('--step is for --checkpoints-dir or --plus-checkpoints-dir')
  if not args.checkpoints_dir and (
      args.model_config or args.allow_model_config_mismatch
  ):
    parser.error(
        '--model-config and --allow-model-config-mismatch are for'
        ' --checkpoints-dir'
    )

  _log_progress()
  # On GPUs jax's default lets float32 matmuls run in TF32, which adds a lead-independent error to the released
  # model's encode/decode; every model is scored at the same precision, 'highest' unless told otherwise.
  jax.config.update('jax_default_matmul_precision', args.matmul_precision)
  entity = args.wandb_entity or os.environ.get('WANDB_ENTITY')
  project = args.wandb_project or os.environ.get('WANDB_PROJECT')
  sources, source_problems = provenance.source_record(
      args.allow_unreproducible or args.no_wandb
  )
  training_run_id = (
      _training_run_id(training_checkpoints) if training_checkpoints else None
  )
  group = (
      _group(args, training_run_id, entity, project)
      if not args.no_wandb
      else args.group
  )
  starts = _start_dates(args)
  output_dir = args.output_dir.rstrip('/')

  data = forecasts.Era5()
  if args.released_v2:
    initial_conditions = released_v2.InitialConditions(
        None
        if args.initial_conditions_cache == 'none'
        else args.initial_conditions_cache
    )
    initial_conditions.prefetch(starts)
    forecaster = released_v2.V2Forecaster(
        released_v2.load_model(args.released_v2, args.v2_spectral_precision),
        data,
        initial_conditions,
    )
    name = (
        args.name
        or 'google-' + pathlib.PurePath(args.released_v2.rstrip('/')).name
    )
    model_kind, config_source, config_check = 'released_v2', None, None
  elif args.released:
    forecaster = forecasts.ReleasedModelForecaster(args.released, data)
    name = args.name or 'google-' + pathlib.PurePath(args.released).stem
    model_kind, config_source, config_check = 'released', None, None
  elif args.plus_checkpoints_dir:
    forecaster = plus_forecasts.PlusCheckpointForecaster(
        args.plus_checkpoints_dir, args.step, data
    )
    model_kind = 'plus_training_checkpoint'
    config_source, config_check = plus_forecasts.CONFIG_FILE, None
  else:
    check_fallback = model_config_check.FallbackCheck(
        entity,
        project,
        training_run_id,
        allow_mismatch=args.allow_model_config_mismatch,
    )
    forecaster = forecasts.TrainingCheckpointForecaster(
        args.checkpoints_dir, args.step, data, check_fallback, args.model_config
    )
    model_kind = 'training_checkpoint'
    config_source = forecaster.model_config_source
    config_check = forecaster.model_config_check
  if training_checkpoints:
    name = (
        args.name
        or f'{group or pathlib.PurePath(training_checkpoints.rstrip("/")).parent.name}-step{args.step}'
    )
  forecast_variables = set(forecaster.variables)
  skill_fields = tuple(
      field
      for field in fields.SKILL_FIELDS
      if field.variable in forecast_variables
  )
  bias_fields = tuple(
      field
      for field in fields.BIAS_FIELDS
      if field.variable in forecast_variables
  )
  unscored = sorted(
      {field.name for field in fields.SKILL_FIELDS + fields.BIAS_FIELDS}
      - {field.name for field in skill_fields + bias_fields}
  )
  if unscored:
    logging.warning(
        'the model forecasts none of %s, which are left unscored', unscored
    )
  paths = {
      key: f'{output_dir}/{key}.nc'
      for key in ('skill', 'scores_per_start', 'bias_maps')
  }
  config = {
      'model': model_kind,
      'checkpoint_path': released or training_checkpoints,
      'step': args.step,
      # the config the model was built from: the run's own ('checkpoint'), 'stored_demo', or a --model-config file;
      # a plus run's own config.yaml
      'model_config_source': config_source,
      # whether a fallback config matched the training run's model on wandb (`model_config_check`)
      'model_config_check': config_check,
      # dinosaur's Fourier transforms: matmuls for plus checkpoints, as they trained (`plus_forecasts`)
      'fourier_transforms': (
          'matmul' if args.plus_checkpoints_dir else 'default'
      ),
      'use_ema': not released,
      'v2_spectral_precision': (
          args.v2_spectral_precision if args.released_v2 else None
      ),
      'initial_conditions_cache': (
          args.initial_conditions_cache if args.released_v2 else None
      ),
      'training_run_id': training_run_id,
      'start_dates': [start.isoformat() for start in starts],
      'n_ensemble_members': args.members,
      'matmul_precision': args.matmul_precision,
      'lead_hours': list(fields.LEAD_HOURS),
      'unscored_fields': unscored,
      'experiment_dir': output_dir,
      'paths': paths,
      'sources': sources,
  }
  print(
      json.dumps(
          {**config, 'name': name, 'group': group}, indent=1, default=str
      ),
      flush=True,
  )

  scores = metrics.Scores(skill_fields, bias_fields)
  for index, (start, ensemble) in enumerate(
      forecasts.ensemble_forecasts(forecaster, starts, args.members)
  ):
    tic = time.time()
    truth = data.truth(start)
    scores.add(start, ensemble, truth)
    latest = (
        scores.per_start()
        .isel({metrics.START_DIM: -1})
        .squared_error.sel({metrics.FIELD_DIM: 'z500'})
    )
    logging.info(
        '%d/%d %s: Z500 member RMSE (m2 s-2) at 24/72/168 h: %s (scored in'
        ' %.1f s)',
        index + 1,
        len(starts),
        start,
        np.sqrt(
            latest.mean(fields.MEMBER_DIM)
            .sel({fields.LEAD_DIM: [24, 72, 168]})
            .values
        ).round(1),
        time.time() - tic,
    )

  skill, bias_maps = scores.skill(), scores.bias_maps()
  _write_netcdf(skill, paths['skill'])
  _write_netcdf(scores.per_start(), paths['scores_per_start'])
  _write_netcdf(bias_maps, paths['bias_maps'])
  logging.info('wrote %s', paths)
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
    wandb_logging.log_scores(run, skill, bias_maps)
    logging.info('logged to %s', run.url)


if __name__ == '__main__':
  main()
