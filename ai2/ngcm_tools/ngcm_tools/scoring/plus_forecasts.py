"""7-day forecasts from neuralgcm.plus training checkpoints, scored as the demo-config checkpoints are.

A plus training run (`python -m neuralgcm.plus.train`) keeps its `TrainConfig` as `config.yaml` in its experiment
directory and saves orbax checkpoints of the leaves of its training state and the model's normalization statistics in
`checkpoints/`. `model_from_plus_checkpoint` rebuilds the model from that config, unsharded as the trainer's evaluations
roll it out, and restores a checkpoint's moving average of parameters (`TrainState.ema_params`, which the trainer's
evaluations and free runs use) and its statistics.

`PlusCheckpointForecaster` rolls the model out through plus's own API, as the trainer's free run does
(`neuralgcm.plus.free_run`): `Model.initial_state` from the start's inputs, `Model.step` to each 6-hourly lead, and
`Model.observe` there and at the start, with the query the demo-config checkpoints are scored on
(`forecasts.observation_queries`). Its inputs and forcings are read by terrax's data loader from the run's ERA5 stores,
which must be the scorer's, as the free run reads them. The demo-config forecaster instead runs terrax's inference
API (`terrax.core.api.forecast_steps`), which cannot run plus's terrax adapter: the adapter's forcings and key are
left as shapes there. The forecast's layout, regridding check and lead-0 accumulations are `forecasts.scored_layout`'s.
"""

import functools
import typing

import coordax as cx
from etils import epath
from flax import nnx
import jax
import jax.numpy as jnp
from neuralgcm.plus import grids as grids_lib
from neuralgcm.plus import model as model_lib
from neuralgcm.plus import nnx_adapter
from neuralgcm.plus import train
from neuralgcm.plus import training
from ngcm_tools import era5
from ngcm_tools.scoring import fields
from ngcm_tools.scoring import forecasts
import numpy as np
import orbax.checkpoint as ocp
import pandas as pd
from terrax.core import coordinates
from terrax.core import parallelism
from terrax.core import xarray_utils
from terrax.training import data_loading
import xarray
import yaml

_SIX_HOURS = np.timedelta64(6, 'h')
# the data keys of a plus run's ERA5 stores, by the key of the scorer's store (`ngcm_tools.era5.STORES`) each must be
_DATA_KEYS = {
    'era5:pressure': 'pressure_era5_path',
    'era5:surface': 'surface_era5_path',
    'era5:precip': 'precip_era5_path',
    'era5:ocean_surface': 'surface_era5_path',
}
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


def _upgrade_time_slices(config):
  """`config` with every `time_slice` written as a `[start, end]` list, as runs before 56530cb wrote them, written as
  `{start, end}`, as `train.TimeSlice` reads it since."""
  if isinstance(config, list):
    return [_upgrade_time_slices(value) for value in config]
  if not isinstance(config, dict):
    return config
  upgraded = {}
  for key, value in config.items():
    if key == 'time_slice' and isinstance(value, list) and len(value) == 2:
      upgraded[key] = {'start': value[0], 'end': value[1]}
    else:
      upgraded[key] = _upgrade_time_slices(value)
  return upgraded


def _upgrade_checkpoints(config: dict) -> dict:
  """`config`, with checkpoint settings in the schema of `train.CheckpointConfig` if written in the one before it.

  Runs before main's #57 wrote top-level `checkpoint_every` and `keep_checkpoint_every` (unset by default); since,
  they are `checkpoints: {save_every, preserve_every}`, with the same meanings, and the old keys fail to parse.

  Raises:
    ValueError: `config` has both the old keys and `checkpoints`.
  """
  old = {
      'checkpoint_every': 'save_every',
      'keep_checkpoint_every': 'preserve_every',
  }
  if not old.keys() & config.keys():
    return config
  if 'checkpoints' in config:
    raise ValueError(
        'the config has both checkpoints and'
        f' {sorted(old.keys() & config.keys())}'
    )
  upgraded = {key: value for key, value in config.items() if key not in old}
  upgraded['checkpoints'] = {
      new: config[key] for key, new in old.items() if key in config
  }
  return upgraded


def run_config(checkpoints_dir: str) -> train.TrainConfig:
  """The config of the plus training run whose `checkpoints` directory is `checkpoints_dir`.

  A config written before the grids' schema (`_upgrade_grids`), the time slices' (`_upgrade_time_slices`) or the
  checkpoint settings' (`_upgrade_checkpoints`) changed is read in the current one.
  """
  path = epath.Path(checkpoints_dir.rstrip('/')).parent / CONFIG_FILE
  if not path.exists():
    raise FileNotFoundError(
        f'no {CONFIG_FILE} beside {checkpoints_dir}: not a plus training run'
    )
  config = _upgrade_checkpoints(
      _upgrade_time_slices(yaml.safe_load(path.read_text()))
  )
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
      # `train._restore` reads the checkpoint's metadata before restoring it
      item_handlers=ocp.StandardCheckpointHandler(),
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


def restore(
    checkpoints_dir: str, step: int
) -> tuple[train.TrainConfig, model_lib.Model, dict[str, xarray.Dataset]]:
  """The config, the model restored at `step` (`model_from_plus_checkpoint`) and the opened ERA5 datasets of the plus
  training run whose `checkpoints` directory is `checkpoints_dir`.

  Raises:
    ValueError: the run's ERA5 stores are not the scorer's (`ngcm_tools.era5.STORES`).
  """
  config = run_config(checkpoints_dir)
  stores = config.data.datasets
  for key, scored in _DATA_KEYS.items():
    if stores.get(key) != era5.STORES[scored]:
      raise ValueError(
          f"the run's {key} is {stores.get(key)}, not the scorer's"
          f' {era5.STORES[scored]}'
      )
  model = model_from_plus_checkpoint(checkpoints_dir, step, config)
  return config, model, config.data.open()


def data_loader(datasets: dict[str, xarray.Dataset]) -> data_loading.DataLoader:
  """terrax's data loader of `datasets`, unsharded, as the trainer's free run reads its inputs and forcings."""
  return data_loading.DataLoader(
      datasets,
      parallelism_mesh=parallelism.Mesh(),
      loading_partition_schema='horizontal',
  )


def _rollout(
    model: model_lib.Model,
    inputs: dict,
    forcings: dict,
    rng: cx.Field,
    queries: dict,
    steps_per_output: int,
    outputs: int,
):
  """The observations of `model` from `inputs` at the start and after each of `outputs` outputs.

  Returns:
    The observations at the start, as fields, and those after each output, as arrays along a leading axis.
  """
  state = model.initial_state(
      data_loading.sel_init_fields(inputs), forcings, rng
  )
  initial = model.observe(state, queries, forcings)

  def body(model, state, _):
    for _ in range(steps_per_output):
      state = model.step(state, forcings)
    observation = model.observe(state, queries, forcings)
    return state, jax.tree.map(
        lambda f: f.data, observation, is_leaf=cx.is_field
    )

  _, later = nnx.scan(
      body, in_axes=(None, nnx.Carry, 0), out_axes=(nnx.Carry, 0)
  )(model, state, jnp.arange(outputs))
  return initial, later


class PlusCheckpointForecaster(forecasts.Forecaster):
  """A neuralgcm.plus model restored from a training checkpoint, with its moving average of parameters.

  Attributes:
    config: the training run's config.
  """

  def __init__(self, checkpoints_dir: str, step: int, data: forecasts.Era5):
    """Restores `step` from `checkpoints_dir`, a plus training run's `checkpoints`.

    Raises:
      ValueError: the run's ERA5 stores are not the scorer's (`ngcm_tools.era5.STORES`).
    """
    self.config, self._model, datasets = restore(checkpoints_dir, step)
    self._data = data
    self._loader = data_loader(datasets)
    self._timedelta = coordinates.TimeDelta(
        _SIX_HOURS * np.arange(len(fields.LEAD_HOURS))
    )
    self._specs = train.rollout_specs(
        self._timedelta,
        self._model.inputs_spec,
        self._model.forcings_spec,
        {},
        datasets,
    )
    steps, remainder = divmod(_SIX_HOURS, self._model.timestep)
    if remainder:
      raise ValueError(
          f'the model timestep {self._model.timestep} does not divide 6 h'
      )
    self._rollout = nnx.jit(
        functools.partial(
            _rollout,
            queries=forecasts.observation_queries(),
            steps_per_output=int(steps),
            outputs=len(fields.LEAD_HOURS) - 1,
        )
    )

  @property
  def variables(self) -> tuple[str, ...]:
    return fields.PRESSURE_VARIABLES + fields.SURFACE_VARIABLES

  def _inputs(self, start: pd.Timestamp):
    """The inputs at `start` and the forcings over the forecast, of one sample without a batch dimension."""
    end = start + pd.Timedelta(hours=fields.LEAD_HOURS[-1])
    (sample,) = list(
        self._loader.build_eval_inputs(
            *self._specs,
            dataset_time_slice=(str(start), str(end)),
            batch_size_per_device=None,
            time_sample_offset=_SIX_HOURS,
            batch_count=1,
        )
    )
    return sample

  def forecast(self, start: pd.Timestamp, seed: int) -> xarray.Dataset:
    inputs, forcings = self._inputs(start)
    initial, later = self._rollout(
        self._model, inputs, forcings, cx.field(jax.random.key(seed))
    )
    initial, later = jax.device_get((initial, later))
    observed = []
    for key in forecasts.OPERATORS:
      at_start = xarray_utils.to_xarray(initial[key])
      variables = {}
      for name, field in initial[key].items():
        if at_start[name].dims != field.dims:
          raise ValueError(
              f'{key} {name}: {at_start[name].dims} is not {field.dims}'
          )
        values = np.concatenate(
            [np.asarray(field.data)[None], np.asarray(later[key][name])]
        )
        variables[name] = (('timedelta',) + field.dims, values)
      observed.append(
          xarray.Dataset(variables, coords=at_start.coords).assign_coords(
              timedelta=self._timedelta.deltas
          )
      )
    return forecasts.scored_layout(xarray.merge(observed), start, self._data)
