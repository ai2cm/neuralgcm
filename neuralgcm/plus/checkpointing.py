"""When checkpoints of training are saved, and which of them are kept."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime

import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_manager

# Number of latest checkpoints kept whatever their steps, so that a run can
# resume from the one before the latest if the latest is unusable.
_LATEST_KEPT = 2


@dataclasses.dataclass(frozen=True)
class CheckpointSchedule:
  """Steps at which checkpoints of training are saved, and which are kept.

  Orbax applies which checkpoints are kept to every checkpoint in the
  directory, including those of earlier runs. So a checkpoint is kept only
  while the schedule that kept it is unchanged: a run resumed with a different
  schedule deletes the checkpoints its own schedule does not keep, which
  `unkept` lists.

  Attributes:
    save_every: Interval in steps between checkpoints.
    keep_every: Interval in steps between checkpoints kept besides the two
      latest and the boundaries, if any.
    boundaries: Steps at which a checkpoint is also saved, and kept: the ends
      of the stages of training.
  """

  save_every: int
  keep_every: int | None = None
  boundaries: tuple[int, ...] = ()

  def preservation_policy(self) -> ocp.checkpoint_managers.PreservationPolicy:
    """Returns the policy deciding which checkpoints are kept."""
    kept: list[ocp.checkpoint_managers.PreservationPolicy] = [
        ocp.checkpoint_managers.LatestN(_LATEST_KEPT),
        ocp.checkpoint_managers.CustomSteps(list(self.boundaries)),
    ]
    if self.keep_every is not None:
      kept.append(ocp.checkpoint_managers.EveryNSteps(self.keep_every))
    return ocp.checkpoint_managers.AnyPreservationPolicy(kept)

  def unkept(self, steps: Sequence[int]) -> list[int]:
    """Returns those of `steps` this schedule does not keep.

    These are deleted at the next save, and are there only if a different
    schedule saved and kept them. The two latest are always kept at first, so
    they are never returned, although they are deleted as later checkpoints
    are saved if this schedule does not keep their steps, whichever schedule
    saved them.

    Args:
      steps: Steps of the checkpoints in a directory.
    """
    steps = sorted(steps)
    # Which checkpoints are kept depends on their steps only.
    infos = [
        checkpoint_manager.CheckpointInfo(step, datetime.datetime.min, None)
        for step in steps
    ]
    kept = self.preservation_policy().should_preserve(
        infos, context=ocp.checkpoint_managers.PreservationContext()
    )
    return [step for step, keep in zip(steps, kept) if not keep]

  def manager(self, directory: str) -> ocp.CheckpointManager:
    """Returns the manager of the checkpoints of this schedule in `directory`.

    Its `save` skips the steps that are not the schedule's.
    """
    return ocp.CheckpointManager(
        directory,
        options=ocp.CheckpointManagerOptions(
            save_decision_policy=ocp.checkpoint_managers.AnySavePolicy([
                ocp.checkpoint_managers.FixedIntervalPolicy(self.save_every),
                ocp.checkpoint_managers.SpecificStepsPolicy(
                    list(self.boundaries)
                ),
            ]),
            preservation_policy=self.preservation_policy(),
        ),
    )
