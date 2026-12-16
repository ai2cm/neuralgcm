"""Trains the model of a YAML configuration as NeuralGCM's reference model.

Usage::

  python -m neuralgcm.plus.reference_train config.yaml [--override KEY=VALUE ...]

The configuration and flags are those of `neuralgcm.plus.train`. The model is
built as a `LearnedParameterizationSpectralDycore`, see `reference_model`, and
trained by terrax's `RolloutTrainer`, so a configuration can be trained with
either the plus `Model` and training loop or the reference model and trainer.

Differences from `neuralgcm.plus.train`:

* At least one evaluation is needed, as `RolloutTrainer` evaluates the loss
  on the batches of the most frequent one.
* The loss is not logged every `log_every` steps. It is recorded with the
  metrics of the most frequent evaluation, as the `loss` evaluation.
* Checkpoints hold the trainer's state, including the model's normalization
  statistics, at `checkpoints.save_every` steps and at the end of each stage; the
  latest and those at stage ends are kept. They are not interchangeable with
  those of `neuralgcm.plus.train`. Their metadata holds this configuration
  under `plus_train_config`, and an empty fiddle model config, so terrax's
  `untrained_model_from_training_dir` cannot rebuild the model from them.
"""

from __future__ import annotations

from collections.abc import Sequence

from absl import app
from absl import logging
import jax
from neuralgcm.plus import train


def main(argv: Sequence[str]) -> None:
  if len(argv) != 2:
    raise app.UsageError(
        'Usage: python -m neuralgcm.plus.reference_train config.yaml'
        ' [--override KEY=VALUE ...] [--remat all] [--z_shards N ...]'
    )
  config = train.load_config(argv[1])
  options = train.parallelism_from_flags()
  logging.info(
      'Training the reference model on %d devices with %s.',
      jax.device_count(),
      options,
  )
  config.run_reference(options)


if __name__ == '__main__':
  app.run(main)
