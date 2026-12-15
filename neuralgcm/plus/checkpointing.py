"""When checkpoints of training are saved, and which of them are kept."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses

import orbax.checkpoint as ocp

# Number of latest checkpoints kept whatever their steps, so that a run can
# resume from the one before the latest if the latest is unusable.
_LATEST_KEPT = 2


@dataclasses.dataclass(frozen=True)
class CheckpointSchedule:
  """Steps at which checkpoints of training are saved, and which are kept.

  Attributes:
    save_every: Interval in steps between checkpoints.
    keep_every: Interval in steps between checkpoints kept for good, if any.
      The two latest checkpoints are always kept as well.
    boundaries: Steps at which a checkpoint is also saved, and kept for good:
      the ends of the stages of training.
  """

  save_every: int
  keep_every: int | None = None
  boundaries: Sequence[int] = ()

  def manager(self, directory: str) -> ocp.CheckpointManager:
    """Returns the manager of the checkpoints of this schedule in `directory`.

    Its `should_save` tells whether a step is one of the schedule's, and its
    `save` skips other steps unless forced.
    """
    kept: list[ocp.checkpoint_managers.PreservationPolicy] = [
        ocp.checkpoint_managers.LatestN(_LATEST_KEPT),
        ocp.checkpoint_managers.CustomSteps(list(self.boundaries)),
    ]
    if self.keep_every is not None:
      kept.append(ocp.checkpoint_managers.EveryNSteps(self.keep_every))
    return ocp.CheckpointManager(
        directory,
        options=ocp.CheckpointManagerOptions(
            save_decision_policy=ocp.checkpoint_managers.AnySavePolicy([
                ocp.checkpoint_managers.FixedIntervalPolicy(self.save_every),
                ocp.checkpoint_managers.SpecificStepsPolicy(
                    list(self.boundaries)
                ),
            ]),
            preservation_policy=ocp.checkpoint_managers.AnyPreservationPolicy(
                kept
            ),
        ),
    )
