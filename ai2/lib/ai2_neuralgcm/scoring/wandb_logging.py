"""Checkpoint scoring runs on Weights & Biases: one run per scored checkpoint, of job type `JOB_TYPE`, keyed as
ai2cm/ace keys its inference runs, so the two read and compare alike.

A scoring run sits in the training run's project, in a group named for the training run, so its scores can be read
beside the training curves; Google's released model is scored once, tagged `REFERENCE_TAG`. Its config is flat,
nested keys joined by dots (`sources.ai2_neuralgcm.commit`), as ACE's; as ACE's, a run scored in a beaker job keeps
the experiment's page as its notes and the job's identifiers as its `environment` config (`ai2_neuralgcm.beaker`).

Skill is logged one row per forecast step (`STEP_KEY`, 6 h each; `LEAD_KEY` gives the lead in hours), under
`inference/mean/<metric>/<field>` for each of `fields.SKILL_FIELDS`, with `METRICS` naming each `metrics.Scores.skill`
variable as ACE names its own: `inference/mean/weighted_rmse/z500` is the members' RMSE. The scores at the steps of
`FIXED_STEPS` are logged again in their rows as `inference/mean_step_N/<metric>/<field>`, as ACE's
`inference/mean_step_20/...`, so they show both in panels and in the runs table. Each bias map goes in the row of its
step as `inference/mean_step_N/bias_map/<field>`, drawn as ACE draws its maps (`plotting`) on a color scale fixed per
field (`BIAS_COLOR_LIMITS`) so that maps compare across runs.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from ai2_neuralgcm import beaker
from ai2_neuralgcm import tracking
from ai2_neuralgcm.scoring import fields
from ai2_neuralgcm.scoring import metrics
from ai2_neuralgcm.scoring import plotting
import wandb
import xarray

# the wandb job type of every scoring run, as of ACE's inference runs; training runs' is tracking.JOB_TYPE
JOB_TYPE = 'inference'
# the forecast step, which every logged score is plotted against; and the forecast lead, in hours
STEP_KEY = 'inference/mean/forecast_step'
LEAD_KEY = 'inference/mean/lead_hours'
STEP_HOURS = 6
# the tag of the run of a reference model, such as Google's released NeuralGCM
REFERENCE_TAG = 'reference'
# the key each `metrics.Scores.skill` variable is logged under
METRICS = {
    'rmse': 'weighted_rmse',
    'rmse_ensemble_mean': 'weighted_rmse_ensemble_mean',
    'crps': 'weighted_crps',
    'bias': 'weighted_bias',
}
# the steps whose scores are also logged as inference/mean_step_N/...: 12 h, 1, 3, 5 and 7 days
FIXED_STEPS = (2, 4, 12, 20, 28)
# each bias map's color scale, symmetric about zero, in the field's units; fixed, so maps compare across runs
BIAS_COLOR_LIMITS = {
    'z500': 200.0,  # m2 s-2, about 20 m of height
    't850': 3.0,  # K
    'q700': 1e-3,  # kg kg-1
    'q850': 1.5e-3,  # kg kg-1
    'u200': 5.0,  # m s-1
    'tp6h': 1.5e-3,  # m per 6 h
    't2m': 4.0,  # K
}
_TITLES = {
    'z500': '500 hPa geopotential',
    't850': '850 hPa temperature',
    'q700': '700 hPa specific humidity',
    'q850': '850 hPa specific humidity',
    'u200': '200 hPa zonal wind',
    'tp6h': '6-hourly precipitation',
    't2m': '2 m temperature',
}


def start_run(
    *,
    entity: str,
    project: str,
    name: str,
    group: str,
    config: Mapping[str, Any],
    output_dir: str,
    reference: bool = False,
    source_problems: Sequence[str] = (),
) -> wandb.Run:
  """Starts the wandb run of one checkpoint's scoring.

  Args:
    entity: the wandb user or team the run is logged to.
    project: the wandb project the run is logged to; the training run's.
    name: the run's name on wandb.
    group: the run's group: the training run's name.
    config: the run's config: the checkpoint, the start dates and members, the source; flattened (`flatten`).
    output_dir: where the scoring writes its files; wandb keeps its local files there if it is local
      (`tracking.wandb_directory`).
    reference: whether the model scored is a reference, tagged `REFERENCE_TAG`.
    source_problems: what keeps the record from rebuilding the source (`ai2_neuralgcm.provenance`), recorded as
      the run's `source_problems` config; a run with any is tagged `tracking.UNREPRODUCIBLE_TAG`.

  Returns:
    The run, which logs against `STEP_KEY`; in a beaker job, noted with the experiment's page
    (`beaker.record_job`).
  """
  if not group:
    raise ValueError("the group is empty: give the training run's name")
  tags = [REFERENCE_TAG] if reference else []
  if source_problems:
    tags.append(tracking.UNREPRODUCIBLE_TAG)
  run = wandb.init(
      entity=entity,
      project=project,
      name=name,
      group=group,
      job_type=JOB_TYPE,
      tags=tags,
      dir=tracking.wandb_directory(output_dir),
      config={
          **flatten({**config, 'source_problems': list(source_problems)}),
          'environment': beaker.environment(),
      },
  )
  beaker.record_job(run)
  run.define_metric(STEP_KEY)
  run.define_metric('*', step_metric=STEP_KEY)
  return run


def flatten(config: Mapping[str, Any], prefix: str = '') -> dict[str, Any]:
  """`config` with nested mappings' keys joined by dots, as ACE's run configs."""
  flat = {}
  for key, value in config.items():
    if isinstance(value, Mapping):
      flat.update(flatten(value, f'{prefix}{key}.'))
    else:
      flat[f'{prefix}{key}'] = value
  return flat


def bias_map_image(
    bias: xarray.DataArray, field_name: str, lead_hours: int
) -> wandb.Image:
  """`bias` (longitude, latitude) drawn as ACE draws maps (`plotting.plot_bias_map`), on its field's fixed scale."""
  figure, caption = plotting.plot_bias_map(
      bias, BIAS_COLOR_LIMITS[field_name], _TITLES[field_name], lead_hours
  )
  return wandb.Image(plotting.to_png(figure), caption=caption)


def _step(lead_hours: int) -> int:
  if lead_hours % STEP_HOURS:
    raise ValueError(
        f'lead {lead_hours} h is not a whole number of {STEP_HOURS} h steps'
    )
  return lead_hours // STEP_HOURS


def _rows(skill: xarray.Dataset) -> dict[int, dict[str, Any]]:
  """The scores at each step, keyed as they are logged; scores that are NaN at lead 0 (accumulations) left out."""
  rows = {}
  for lead in skill[fields.LEAD_DIM].values:
    step = _step(int(lead))
    row = {STEP_KEY: step, LEAD_KEY: int(lead)}
    for variable, metric in METRICS.items():
      for name in skill[metrics.FIELD_DIM].values:
        value = float(
            skill[variable].sel(
                {metrics.FIELD_DIM: name, fields.LEAD_DIM: lead}
            )
        )
        if lead == 0 and np.isnan(value):
          continue
        row[f'inference/mean/{metric}/{name}'] = value
        if step in FIXED_STEPS:
          row[f'inference/mean_step_{step}/{metric}/{name}'] = value
    rows[step] = row
  return rows


def log_scores(
    run: wandb.Run,
    skill: xarray.Dataset,
    bias_maps: xarray.Dataset | None,
) -> None:
  """Logs `skill` (`metrics.Scores.skill`) one row per step, and each of `bias_maps` as an image in its step's row."""
  rows = _rows(skill)
  if bias_maps is not None:
    for lead in bias_maps[fields.LEAD_DIM].values:
      step = _step(int(lead))
      for name in bias_maps.data_vars:
        rows[step][f'inference/mean_step_{step}/bias_map/{name}'] = (
            bias_map_image(
                bias_maps[name].sel({fields.LEAD_DIM: lead}),
                str(name),
                int(lead),
            )
        )
  for step in sorted(rows):
    run.log(rows[step])
