"""Trains neuralgcm's TL63 demo atmosphere config on our copy of Google's ERA5 stores.

  python ai2/scripts/demo_config/train_demo_config.py EXPERIMENT_DIR [--overrides JSON] \
      [--wandb-entity ENTITY --wandb-project PROJECT] [--wandb-name NAME] [--allow-unreproducible | --no-wandb]

The config is `ngcm_tools.demo_config.build_config`: `--overrides` sets any of
`demo_hybrid_atmosphere_config.get_config`'s keyword arguments, e.g.
'{"train_stage_durations": [100, 100]}' (lists become tuples), and the extra
keys `demo_config` documents (warmup, gradient clipping, Muon, a final decay).

EXPERIMENT_DIR receives checkpoints and metrics, on local disk or gs:// (see
`ngcm_tools.gcs_folders` for what writing to gs:// needs). The spherical
harmonic transforms do their Fourier part as matmuls
(`ngcm_tools.fourier_matmul`), and terrax vectorizes its rollouts with the
batch outermost (`ngcm_tools.terrax_patches`), both so a batch split across
GPUs stays split.

Logs terrax's progress to stderr: step and loss every eval_cadence/100 steps,
the time per eval_cadence steps, and each eval pass's time.

Tracks the run on Weights & Biases through `ngcm_tools.launch.run_training`:
the trainer's metrics (also still written to EXPERIMENT_DIR/metrics as JSON),
its config, and the commits of this repository and its submodules. As that
launcher does, it refuses to start from uncommitted or unpushed source unless
--allow-unreproducible (the run is then tagged `unreproducible`). The entity
and project default to wandb's WANDB_ENTITY and WANDB_PROJECT; the name to
EXPERIMENT_DIR's last part. A run relaunched into EXPERIMENT_DIR continues its
wandb run. wandb needs WANDB_API_KEY (or `wandb login`), or WANDB_MODE=offline
to log locally and `wandb sync` later. --no-wandb trains without it, writing
only the JSON metrics.
"""

import argparse
import json
import logging
import os

import fiddle as fdl
import jax
from neuralgcm.training import rollout_training
from ngcm_tools import demo_config
from ngcm_tools import era5
from ngcm_tools import fourier_matmul
from ngcm_tools import gcs_folders
from ngcm_tools import launch
from ngcm_tools import terrax_patches
from ngcm_tools import tracking
from terrax.training import trainer


def _log_progress() -> None:
  # terrax reports progress with logging.info on the root logger, which Python
  # drops by default (WARNING). absl, which orbax logs through, installs its
  # own root handler on import; route everything through one INFO handler and
  # keep the chatty libraries at WARNING.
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


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('experiment_dir')
  parser.add_argument(
      '--overrides',
      default='{}',
      help='JSON object of get_config keyword arguments and extra keys',
  )
  parser.add_argument(
      '--wandb-entity', help='wandb user or team; default WANDB_ENTITY'
  )
  parser.add_argument(
      '--wandb-project', help='wandb project; default WANDB_PROJECT'
  )
  parser.add_argument(
      '--wandb-name',
      help="the run's wandb name; default EXPERIMENT_DIR's last part",
  )
  parser.add_argument(
      '--allow-unreproducible',
      action='store_true',
      help='start even if the source is uncommitted or unpushed',
  )
  parser.add_argument(
      '--no-wandb', action='store_true', help='do not track the run on wandb'
  )
  args = parser.parse_args()

  overrides, extras = demo_config.split_overrides(json.loads(args.overrides))
  print(
      json.dumps(
          {
              'devices': [str(d) for d in jax.devices()],
              'stores': era5.STORES,
              'overrides': overrides,
              **extras,
              'experiment_dir': args.experiment_dir,
          },
          indent=1,
          default=str,
      ),
      flush=True,
  )

  _log_progress()
  gcs_folders.use_folder_markers()
  fourier_matmul.use_matmul_fourier_transforms()
  terrax_patches.use_batch_outer_vmap()
  config = demo_config.build_config(args.experiment_dir, overrides, extras)
  jax.config.update('jax_traceback_filtering', 'off')
  if args.no_wandb:
    rollout_training.run_training(config)
    return
  config.online_metrics_saver = fdl.Config(
      tracking.WandbMetricsSaver,
      json_metrics_saver=fdl.Config(trainer.JsonMetricsSaver, metrics_dir=''),
  )
  launch.run_training(
      config,
      args.experiment_dir,
      entity=args.wandb_entity or os.environ.get('WANDB_ENTITY'),
      project=args.wandb_project or os.environ.get('WANDB_PROJECT'),
      name=args.wandb_name or launch.default_wandb_name(args.experiment_dir),
      allow_unreproducible=args.allow_unreproducible,
  )


if __name__ == '__main__':
  main()
