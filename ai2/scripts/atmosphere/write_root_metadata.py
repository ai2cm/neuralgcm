"""Writes a demo-config run's root checkpoint metadata: its model's config, as terrax's trainer keeps it.

  python ai2/scripts/atmosphere/write_root_metadata.py EXPERIMENT_DIR [--overrides JSON] [--compare-to PATH] \
      [--dry-run] [OTHER TRAIN_ARGS...]

Writes EXPERIMENT_DIR/checkpoints/metadata/_ROOT_METADATA from `ngcm_tools.demo_config.build_config` with
`--overrides` (the run's, as given to train_demo_config.py; other arguments are ignored, so a launcher can pass its
training arguments through), serialized as `neuralgcm.training.rollout_training.run_training` serializes it for the
trainer. Scoring and free runs build the model from it. A run resumed on gs:// loses it (see resume_demo_config.sh),
and a run started from another run's checkpoint with a different model, e.g. with `level_taper`, must not take the
source run's.

--compare-to PATH reports whether the config written equals the one in another run's _ROOT_METADATA (a file or
gs:// path), equals it apart from the learned physics' taper, or differs otherwise. --dry-run writes nothing.
"""

import argparse
import json
import sys

from etils import epath
import fiddle as fdl
from fiddle.experimental import serialization
from ngcm_tools import demo_config
from terrax.core import checkpointing as model_checkpointing
from terrax.core import parallelism

ROOT_METADATA = 'checkpoints/metadata/_ROOT_METADATA'
# terrax.training.checkpointing._MODEL_CONFIG_KEY
MODEL_CONFIG_KEY = 'fiddle_model_config'


def root_metadata(overrides: dict) -> dict:
  """The root metadata terrax's trainer writes for the demo config with `overrides`."""
  config = demo_config.build_config(
      'unused', *demo_config.split_overrides(overrides)
  )
  model = parallelism.update_mesh_properties(config.model, mesh=None)
  model_config = model_checkpointing.without_paths(
      json.loads(serialization.dump_json(model))
  )
  return {
      'internal_metadata': {},
      'custom_metadata': {MODEL_CONFIG_KEY: model_config},
  }


def compare(model_config: dict, other: dict) -> str:
  """How `model_config` differs from `other`: not, only in the learned physics' taper, or otherwise."""
  if model_config == other:
    return 'equal'
  config = serialization.load_json(json.dumps(model_config))
  if 'tendency_taper' in fdl.ordered_arguments(config.learned_physics):
    del config.learned_physics.tendency_taper
    untapered = model_checkpointing.without_paths(
        json.loads(serialization.dump_json(config))
    )
    if untapered == other:
      return 'equal apart from learned_physics.tendency_taper'
  return 'different'


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('experiment_dir')
  parser.add_argument('--overrides', default='{}')
  parser.add_argument('--compare-to')
  parser.add_argument('--dry-run', action='store_true')
  args, _ = parser.parse_known_args()

  metadata = root_metadata(json.loads(args.overrides))
  if args.compare_to:
    other = json.loads(epath.Path(args.compare_to).read_text())
    outcome = compare(
        metadata['custom_metadata'][MODEL_CONFIG_KEY],
        other['custom_metadata'][MODEL_CONFIG_KEY],
    )
    print(f'model config vs {args.compare_to}: {outcome}')
  path = epath.Path(args.experiment_dir) / ROOT_METADATA
  if args.dry_run:
    print(f'would write {path}')
    return
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(metadata))
  print(f'wrote {path}')


if __name__ == '__main__':
  sys.exit(main())
