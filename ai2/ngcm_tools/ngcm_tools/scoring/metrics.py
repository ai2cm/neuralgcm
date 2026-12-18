"""Forecast skill and time-mean bias against ERA5, accumulated one start date at a time.

`Scores.add` takes each start date's ensemble and the ERA5 over it (laid out as `fields` describes) and keeps, per
start date and lead, the area means the scores are built from:

  squared error        of each member, and of the ensemble mean
  error                of each member (forecast minus ERA5), whose mean is the global-mean bias
  CRPS                 of the ensemble, from its members: mean |member - ERA5| minus half the mean |member - member'|
                       over distinct pairs (the fair estimate, terrax's `CRPS` metric)

NaNs are kept, not skipped, so a forecast that blows up shows; accumulated variables are NaN at lead 0. Area
means are weighted by the area of each latitude's band, normalized to mean 1, as terrax's `GridAreaWeighting`
weights the demo config's evaluation. `metrics_test.py` checks both against terrax. They are computed here rather
than with terrax's metrics because the scores keep NaNs and are accumulated per start date on xarray data. `Scores.skill` gives, at every lead, the RMSE of the members (the root of the mean squared error
over start dates, members and area), the RMSE of the ensemble mean, the mean CRPS, and the global-mean bias. `Scores.bias_maps` gives the
forecast minus ERA5 at `fields.BIAS_LEAD_HOURS`, averaged over start dates and members.
"""

import numpy as np
import pandas as pd
import xarray

from ngcm_tools.scoring import fields

START_DIM = 'start'
FIELD_DIM = 'field'


def area_weights(latitude: xarray.DataArray) -> xarray.DataArray:
  """The area of each latitude's band, normalized to mean 1 over the latitudes.

  As terrax's `GridAreaWeighting`: a band runs from midway to the latitude below to midway to the one above, and
  from the poles at the ends, so its area is proportional to the difference of the sines of its bounds.
  """
  radians = np.deg2rad(latitude.values)
  order = np.argsort(radians)
  ascending = radians[order]
  bounds = np.concatenate(
      [[-np.pi / 2], (ascending[:-1] + ascending[1:]) / 2, [np.pi / 2]]
  )
  weights = np.empty_like(radians)
  weights[order] = np.sin(bounds[1:]) - np.sin(bounds[:-1])
  return latitude.copy(data=weights / weights.mean())


def _area_mean(values: xarray.DataArray) -> xarray.DataArray:
  return (values * area_weights(values.latitude)).mean(
      ['longitude', 'latitude'], skipna=False
  )


def _crps(
    ensemble: xarray.DataArray, truth: xarray.DataArray
) -> xarray.DataArray:
  """The fair CRPS of `ensemble` (along `fields.MEMBER_DIM`) at each point."""
  members = ensemble.sizes[fields.MEMBER_DIM]
  skill = abs(ensemble - truth).mean(fields.MEMBER_DIM, skipna=False)
  other = ensemble.rename({fields.MEMBER_DIM: 'other_member'})
  # the diagonal (a member against itself) adds nothing
  spread = abs(ensemble - other).sum(
      [fields.MEMBER_DIM, 'other_member'], skipna=False
  ) / (members * (members - 1))
  return skill - 0.5 * spread


class Scores:
  """The scores of an ensemble forecaster on `fields`, accumulated over start dates.

  Attributes:
    skill_fields: the fields scored for skill.
    bias_fields: the fields whose bias is mapped.
  """

  def __init__(
      self,
      skill_fields: tuple[fields.Field, ...],
      bias_fields: tuple[fields.Field, ...],
  ):
    if not skill_fields and not bias_fields:
      raise ValueError(
          'nothing to score: give skill fields, bias fields or both'
      )
    self.skill_fields = skill_fields
    self.bias_fields = bias_fields
    self._per_start = []
    self._bias_sums = None
    self._bias_count = 0

  def add(
      self, start: pd.Timestamp, ensemble: xarray.Dataset, truth: xarray.Dataset
  ) -> None:
    """Adds the scores of `ensemble`, forecast from `start`, against `truth`.

    Raises:
      ValueError: `ensemble` has fewer than two members (CRPS needs two), lacks a field, or is at other leads than
        `truth`.
    """
    members = ensemble.sizes.get(fields.MEMBER_DIM, 0)
    if members < 2:
      raise ValueError(
          'CRPS needs an ensemble of at least 2 members along'
          f' {fields.MEMBER_DIM!r}, got {members}'
      )
    if not np.array_equal(
        ensemble[fields.LEAD_DIM].values, truth[fields.LEAD_DIM].values
    ):
      raise ValueError('the ensemble and the truth are at different leads')
    for field in self.skill_fields + self.bias_fields:
      if field.variable not in ensemble:
        raise ValueError(
            f'the ensemble has no {field.variable}, which {field.name} is'
            ' scored on'
        )

    squared_error, ensemble_mean_squared_error, crps, error = [], [], [], []
    for field in self.skill_fields:
      forecast, target = field.select(ensemble), field.select(truth)
      squared_error.append(_area_mean((forecast - target) ** 2))
      ensemble_mean_squared_error.append(
          _area_mean(
              (forecast.mean(fields.MEMBER_DIM, skipna=False) - target) ** 2
          )
      )
      crps.append(_area_mean(_crps(forecast, target)))
      error.append(_area_mean(forecast - target))
    names = [field.name for field in self.skill_fields]
    stack = lambda values: xarray.concat(
        values, dim=pd.Index(names, name=FIELD_DIM)
    )
    self._per_start.append(
        xarray.Dataset({
            'squared_error': stack(squared_error),
            'ensemble_mean_squared_error': stack(ensemble_mean_squared_error),
            'crps': stack(crps),
            'error': stack(error),
        }).expand_dims({START_DIM: [np.datetime64(start, 'ns')]})
    )

    bias = xarray.Dataset({
        field.name: (
            (field.select(ensemble) - field.select(truth))
            .sel({fields.LEAD_DIM: list(fields.BIAS_LEAD_HOURS)})
            .mean(fields.MEMBER_DIM, skipna=False)
        )
        for field in self.bias_fields
    })
    self._bias_sums = (
        bias if self._bias_sums is None else self._bias_sums + bias
    )
    self._bias_count += 1

  def _require_some(self) -> None:
    if not self._bias_count:
      raise ValueError('no start date has been added')

  def per_start(self) -> xarray.Dataset:
    """Each start date's area-mean squared errors, CRPS and errors, along `START_DIM`, `FIELD_DIM` and the leads."""
    self._require_some()
    return xarray.concat(self._per_start, dim=START_DIM)

  def skill(self) -> xarray.Dataset:
    """The RMSE of the members, the RMSE of the ensemble mean, the CRPS and the global-mean bias (forecast minus
    ERA5, over start dates and members), along `FIELD_DIM` and the leads."""
    per_start = self.per_start()
    return xarray.Dataset({
        'rmse': np.sqrt(
            per_start.squared_error.mean(
                [START_DIM, fields.MEMBER_DIM], skipna=False
            )
        ),
        'rmse_ensemble_mean': np.sqrt(
            per_start.ensemble_mean_squared_error.mean(START_DIM, skipna=False)
        ),
        'crps': per_start.crps.mean(START_DIM, skipna=False),
        'bias': per_start.error.mean(
            [START_DIM, fields.MEMBER_DIM], skipna=False
        ),
    })

  def bias_maps(self) -> xarray.Dataset:
    """Forecast minus ERA5, averaged over start dates and members, at `fields.BIAS_LEAD_HOURS`, by field name."""
    self._require_some()
    bias = self._bias_sums / self._bias_count
    for field in self.bias_fields:
      bias[field.name].attrs.update(
          units=field.units,
          variable=field.variable,
          level=field.level or 'surface',
      )
    bias.attrs['start_count'] = self._bias_count
    return bias
