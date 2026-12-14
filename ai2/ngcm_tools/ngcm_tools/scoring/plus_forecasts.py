"""7-day forecasts from neuralgcm.plus training checkpoints, run as the scorer runs demo-config checkpoints.

A plus training run (`python -m neuralgcm.plus.train`, launched through ai2/scripts/plus/run_patched.py) keeps its
`TrainConfig` as `config.yaml` in its experiment directory and saves orbax checkpoints of the leaves of its training
state and the model's normalization statistics in `checkpoints/`. `model_from_plus_checkpoint` rebuilds the model
from that config, unsharded as the trainer's evaluations roll it out, and restores a checkpoint's moving average of
parameters (`TrainState.ema_params`, which the trainer's evaluations and free runs use) and its statistics.
`PlusCheckpointForecaster` wraps it in plus's terrax adapter (`neuralgcm.plus.terrax_model.TerraxModel`) and
forecasts through `forecasts.InferenceModelForecaster`, so the inputs, dynamic inputs, observations, layout and
regridding are those of the demo-config checkpoints' scores.

The trainer runs with dinosaur's Fourier transforms as matmuls (`ngcm_tools.fourier_matmul`, applied by
run_patched.py); `PlusCheckpointForecaster` applies the same patch before it builds the model.
"""

import typing

from etils import epath
from flax import nnx
import jax.numpy as jnp
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import terrax_model
from neuralgcm.plus import train
from neuralgcm.plus import training
from ngcm_tools import fourier_matmul
from ngcm_tools.scoring import forecasts
import orbax.checkpoint as ocp
from terrax.core import parallelism
import yaml

# the file a plus training run keeps its `TrainConfig` in, in its experiment directory (`train.TrainConfig.run`)
CONFIG_FILE = 'config.yaml'


def _upgrade_grids(grids: dict) -> dict:
  """`grids`, in the schema of `grids.GridsConfig` since ac88c7d if written in the one before it.

  Before ac88c7d a run's model grid was `truncation` and its dycore grid named its nodes; since, the model grid is
  `model: {truncation}` and the dycore grid's nodes follow from its truncation and `dealiasing`. The grids built are
  the same, so a config written before is read as the one with the same grids written since.

  Raises:
    ValueError: the dycore grid's nodes are not those of any `dealiasing` at its truncation.
  """
  if 'truncation' not in grids:
    return grids
  upgraded = {key: value for key, value in grids.items() if key != 'truncation'}
  upgraded['model'] = {'truncation': grids['truncation']}
  dycore = grids.get('dycore')
  if dycore is not None:
    nodes = (dycore['longitude_nodes'], dycore['latitude_nodes'])
    for dealiasing in typing.get_args(grids_lib.Dealiasing):
      candidate = grids_lib.DycoreGridConfig(dycore['truncation'], dealiasing)
      if (candidate.longitude_nodes, candidate.latitude_nodes) == nodes:
        upgraded['dycore'] = {
            'truncation': dycore['truncation'],
            'dealiasing': dealiasing,
        }
        break
    else:
      raise ValueError(
          f'the dycore grid {dycore} is not that of any dealiasing at its'
          ' truncation'
      )
  return upgraded


def run_config(checkpoints_dir: str) -> train.TrainConfig:
  """The config of the plus training run whose `checkpoints` directory is `checkpoints_dir`.

  A config written before the grids' schema changed (`_upgrade_grids`) is read in the current one.
  """
  path = epath.Path(checkpoints_dir.rstrip('/')).parent / CONFIG_FILE
  if not path.exists():
    raise FileNotFoundError(
        f'no {CONFIG_FILE} beside {checkpoints_dir}: not a plus training run'
    )
  config = yaml.safe_load(path.read_text())
  config['model']['grids'] = _upgrade_grids(config['model']['grids'])
  return train.TrainConfig.from_dict(config)


def model_from_plus_checkpoint(
    checkpoints_dir: str, step: int, config: train.TrainConfig
) -> model_lib.Model:
  """The model of `config` with the moving average of parameters and the normalization statistics of `step`.

  The checkpoint is restored as the trainer resumes from one (`train._restore`), into a training state of the
  model's parameters and `config`'s optimizer, which raises if the checkpoint's arrays do not fit it.
  """
  model = config.model.build(
      parallelism.Mesh(), config.model_data.load(), nnx.Rngs(config.seed)
  )
  params = nnx.state(model, nnx.Param)
  state = training.TrainState(
      params,
      config.optimizer.build().init(params),
      params,
      jnp.zeros((), jnp.int32),
  )
  statistics = nnx.state(model, nnx_adapter.NORMALIZATION_STATISTICS)
  with ocp.CheckpointManager(
      checkpoints_dir,
      options=ocp.CheckpointManagerOptions(read_only=True),
  ) as manager:
    if step not in manager.all_steps():
      raise ValueError(
          f'{checkpoints_dir} has no checkpoint of step {step}; it has'
          f' {sorted(manager.all_steps())}'
      )
    state, statistics = train._restore(  # pylint: disable=protected-access
        manager, step, state, statistics
    )
  nnx.update(model, state.ema_params)
  nnx.update(model, statistics)
  return model


class PlusCheckpointForecaster(forecasts.InferenceModelForecaster):
  """A neuralgcm.plus model restored from a training checkpoint, with its moving average of parameters.

  Attributes:
    config: the training run's config.
  """

  def __init__(self, checkpoints_dir: str, step: int, data: forecasts.Era5):
    """Restores `step` from `checkpoints_dir`, a plus training run's `checkpoints`."""
    fourier_matmul.use_matmul_fourier_transforms()
    self.config = run_config(checkpoints_dir)
    model = model_from_plus_checkpoint(checkpoints_dir, step, self.config)
    super().__init__(terrax_model.TerraxModel(model), data)
