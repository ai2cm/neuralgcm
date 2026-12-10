"""The wandb conventions of our training runs that scoring relies on.

Our training launcher keeps a training run's wandb run id in its run directory
(`RUN_ID_FILE`) and saves the trainer's whole fiddle config on the run
(`FIDDLE_CONFIG_FILE`); training runs have the job type `JOB_TYPE`. A run whose
record does not rebuild its source (`provenance`) is tagged
`UNREPRODUCIBLE_TAG`.
"""

import os
import tempfile

from absl import logging

# the wandb job type of training runs; scoring runs' is 'inference'
JOB_TYPE = 'training'
# the file in a run directory that keeps its wandb run's id
RUN_ID_FILE = 'wandb_run_id'
# the file in the wandb run that keeps the trainer's whole fiddle config
FIDDLE_CONFIG_FILE = 'fiddle_config.txt'
# the tag of a run whose record does not rebuild its source
UNREPRODUCIBLE_TAG = 'unreproducible'


def wandb_directory(experiment_dir: str) -> str:
  """Where wandb keeps the local files of the run in `experiment_dir`.

  They are kept in the run directory if it is local, else in `WANDB_DIR`, else
  in a new temporary directory. An online run streams to wandb's server and
  needs no local files once it ends; an offline run's are its only copy until
  `wandb sync` uploads them, so a temporary directory is logged as a warning.
  """
  if '://' not in experiment_dir:
    return experiment_dir
  if os.environ.get('WANDB_DIR'):
    return os.environ['WANDB_DIR']
  temporary = tempfile.mkdtemp(prefix='wandb-')
  if os.environ.get('WANDB_MODE') in ('offline', 'dryrun'):
    logging.warning(
        'wandb keeps this offline run only in %s, a temporary directory:'
        ' upload it with `wandb sync` before the directory is removed, or set'
        ' WANDB_DIR to keep it elsewhere',
        temporary,
    )
  return temporary
