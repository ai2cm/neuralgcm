"""When checkpoints of training are saved, and which of them are preserved."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime

import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_manager

# Number of latest checkpoints preserved whatever their steps, so that a run
# can resume from the one before the latest if the latest is unusable.
_LATEST_PRESERVED = 2


@dataclasses.dataclass(frozen=True)
class CheckpointSchedule:
  """Steps at which checkpoints are saved, and which of them are preserved.

  Orbax applies which checkpoints are preserved to every checkpoint in the
  directory, including those of earlier runs. So a checkpoint is preserved
  only while the schedule that preserved it is unchanged: a run resumed with a
  different schedule deletes the checkpoints its own schedule does not
  preserve, which `unpreserved` lists.

  Attributes:
    save_every: Interval in steps between checkpoints.
    preserve_every: Interval in steps between checkpoints preserved besides
      the two latest and the boundaries, if any.
    boundaries: Steps at which a checkpoint is also saved, and preserved: the
      ends of the stages of training.
  """

  save_every: int
  preserve_every: int | None
  boundaries: tuple[int, ...]

  def preservation_policy(self) -> ocp.checkpoint_managers.PreservationPolicy:
    """Returns the policy deciding which checkpoints are preserved."""
    policies: list[ocp.checkpoint_managers.PreservationPolicy] = [
        ocp.checkpoint_managers.LatestN(_LATEST_PRESERVED),
        ocp.checkpoint_managers.CustomSteps(list(self.boundaries)),
    ]
    if self.preserve_every is not None:
      policies.append(ocp.checkpoint_managers.EveryNSteps(self.preserve_every))
    return ocp.checkpoint_managers.AnyPreservationPolicy(policies)

  def unpreserved(self, steps: Sequence[int]) -> list[int]:
    """Returns those of `steps` this schedule does not preserve.

    These are deleted at the next save, and are there only if a different
    schedule saved and preserved them. The two latest are always preserved at
    first, so they are never returned, although they are deleted as later
    checkpoints are saved if this schedule does not preserve their steps,
    whichever schedule saved them.

    Args:
      steps: Steps of the checkpoints in a directory.
    """
    steps = sorted(steps)
    # Which checkpoints are preserved depends on their steps only.
    infos = [
        checkpoint_manager.CheckpointInfo(step, datetime.datetime.min, None)
        for step in steps
    ]
    preserved = self.preservation_policy().should_preserve(
        infos, context=ocp.checkpoint_managers.PreservationContext()
    )
    return [step for step, keep in zip(steps, preserved) if not keep]

  def manager(self, directory: str) -> ocp.CheckpointManager:
    """Returns the manager of the checkpoints of this schedule in `directory`.

    Its `save` skips the steps that are not the schedule's.
    Checkpoints are saved and restored with `ocp.args.StandardSave` and
    `ocp.args.StandardRestore`.
    """
    return ocp.CheckpointManager(
        directory,
        # Registered so that a checkpoint's metadata can be read before it is
        # restored.
        item_handlers=ocp.StandardCheckpointHandler(),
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
