"""Saves an inference checkpoint from a training checkpoint of a training run.

Usage::

  python -m neuralgcm.plus.export_inference_checkpoint EXPERIMENT_DIR \
      [--step STEP] [--output PATH]

EXPERIMENT_DIR is the experiment directory of a run of `neuralgcm.plus.train`.
The training checkpoint of ``--step``, or of the latest step if it is
``latest`` (the default), is saved as an inference checkpoint (see
`inference_checkpoint`) to ``--output``, by default
``inference_checkpoints/<step>`` in the experiment directory, which must not
exist. Training checkpoints of either layout (see `checkpointing`) are read,
including those in the ``checkpoints`` directory of older runs.

The model config is the one the checkpoint records, or, for a checkpoint from
before records, that of the run's ``config.yaml``. The model data is read
from the files ``config.yaml`` names. This runs in a single process, on the
host's default device.
"""

from __future__ import annotations

from collections.abc import Sequence
import os

from absl import app
from absl import flags
from absl import logging
from etils import epath
from flax import nnx
import jax.numpy as jnp
from neuralgcm.plus import checkpointing
from neuralgcm.plus import inference_checkpoint
from neuralgcm.plus import train
from neuralgcm.plus import training
from terrax.core import parallelism
import yaml

_STEP = flags.DEFINE_string(
    'step',
    'latest',
    'Step of the training checkpoint, or "latest" for the latest one.',
)
_OUTPUT = flags.DEFINE_string(
    'output',
    None,
    'Directory of the inference checkpoint, which must not exist. Defaults to'
    ' inference_checkpoints/<step> in the experiment directory.',
)

_LATEST = 'latest'

flags.register_validator(
    'step',
    lambda value: value == _LATEST or value.isdigit(),
    message='--step must be "latest" or a non-negative integer.',
)


def export(experiment_dir: str, step: int | None, output: str | None) -> str:
  """Saves an inference checkpoint of a training checkpoint, returning its path.

  Args:
    experiment_dir: Experiment directory of the training run, holding its
      `config.yaml` and training checkpoints.
    step: Step of the training checkpoint, or None for the latest.
    output: Directory of the inference checkpoint, which must not exist, or
      None for `inference_checkpoints/<step>` in the experiment directory.

  Raises:
    ValueError: If there is no such training checkpoint, or the output
      exists.
  """
  with open(os.path.join(experiment_dir, 'config.yaml')) as f:
    config = train.TrainConfig.from_dict(yaml.safe_load(f))
  directory = checkpointing.train_checkpoint_dir(experiment_dir)
  with checkpointing.read_only_manager(directory) as checkpoints:
    steps = checkpoints.all_steps()
    if step is None:
      if not steps:
        raise ValueError(f'{directory} has no training checkpoints.')
      step = max(steps)
    elif step not in steps:
      raise ValueError(
          f'{directory} has no training checkpoint of step {step}, only of'
          f' steps {sorted(steps)}.'
      )
    if output is None:
      output = os.path.join(
          checkpointing.inference_checkpoint_dir(experiment_dir), str(step)
      )
    if epath.Path(output).exists():
      raise ValueError(f'{output} exists.')
    record = checkpointing.model_config_record(checkpoints, step)
    model_config = config.model
    if record is not None:
      model_config = inference_checkpoint.model_config_from_record(
          record, config.model.remat
      )
    model_data = config.model_data.load()
    # Parameters and statistics are replaced by the checkpoint's.
    model = model_config.build(
        parallelism.Mesh(), model_data, nnx.Rngs(config.seed)
    )
    params = nnx.state(model, nnx.Param)
    ema_params, statistics = checkpointing.restore_ema_params(
        checkpoints,
        step,
        params,
        nnx.state(model, train.NORMALIZATION_STATISTICS),
        lambda: training.TrainState(
            params,
            config.optimizer.build().init(params),
            params,
            jnp.zeros((), jnp.int32),
        ),
    )
  nnx.update(model, statistics)
  inference_checkpoint.save(output, model_config, model_data, model, ema_params)
  return output


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.export_inference_checkpoint'
        ' EXPERIMENT_DIR [--step STEP] [--output PATH]'
    )
  step = None if _STEP.value == _LATEST else int(_STEP.value)
  path = export(argv[1], step, _OUTPUT.value)
  logging.info('Saved the inference checkpoint %s.', path)


if __name__ == '__main__':
  app.run(main)
