"""When checkpoints of training are saved, and which of them are preserved."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
import contextlib
import dataclasses
import datetime
import signal
import threading

import jax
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
    save_after_seconds: Seconds after the latest checkpoint from which a
      checkpoint is also saved at the next step, or None to save by steps
      only. With it set, a checkpoint is also saved at the first step offered
      when there is no checkpoint, or when the latest was written longer ago,
      as after resuming. Not saved while an earlier checkpoint is still being
      written.
    preserve_every: Interval in steps between checkpoints preserved besides
      the two latest and the boundaries, if any.
    boundaries: Steps at which a checkpoint is also saved, and preserved: the
      ends of the stages of training.
  """

  save_every: int
  save_after_seconds: int | None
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

  def save_policy(self) -> ocp.checkpoint_managers.SaveDecisionPolicy:
    """Returns the policy deciding whether a checkpoint is saved at a step.

    Besides the steps of this schedule, a checkpoint is saved when orbax
    detects a preemption, which it does only for multi-process runs
    initialized by `jax.distributed`. `termination_requests` covers
    single-process runs.
    """
    policies: list[ocp.checkpoint_managers.SaveDecisionPolicy] = [
        ocp.checkpoint_managers.FixedIntervalPolicy(self.save_every),
        ocp.checkpoint_managers.SpecificStepsPolicy(list(self.boundaries)),
        ocp.checkpoint_managers.PreemptionCheckpointingPolicy(),
    ]
    if self.save_after_seconds is not None:
      policies.append(
          ocp.checkpoint_managers.ContinuousCheckpointingPolicy(
              minimum_interval_secs=self.save_after_seconds
          )
      )
    return ocp.checkpoint_managers.AnySavePolicy(policies)

  def manager(self, directory: str) -> ocp.CheckpointManager:
    """Returns the manager of the checkpoints of this schedule in `directory`.

    Its `save` skips the steps `save_policy` does not save, unless forced.
    Checkpoints are saved and restored with `ocp.args.StandardSave` and
    `ocp.args.StandardRestore`.
    """
    return ocp.CheckpointManager(
        directory,
        # Registered so that a checkpoint's metadata can be read before it is
        # restored.
        item_handlers=ocp.StandardCheckpointHandler(),
        options=ocp.CheckpointManagerOptions(
            save_decision_policy=self.save_policy(),
            preservation_policy=self.preservation_policy(),
        ),
    )


class TrainingInterrupted(Exception):
  """Training stopped before its last step, on a request to terminate."""


@contextlib.contextmanager
def termination_requests() -> Generator[Callable[[], bool]]:
  """Yields a function telling whether SIGTERM asked the process to terminate.

  Within the context, the first SIGTERM is recorded rather than ending the
  process, so that training can save a checkpoint and stop at its next step.
  Cluster managers commonly send SIGTERM some time before they kill a
  preempted job. A second SIGTERM goes to the previous handler, by default
  ending the process, so that a run stuck before its next step, such as in
  compilation or a long evaluation, can still be stopped. The previous
  handler is restored on exit.

  This is for single-process training. In three cases SIGTERM is left to its
  current handler and the function always returns False. The first is a
  multi-process run initialized by `jax.distributed`. Such a run has jax's
  preemption notifier, which orbax's `PreemptionCheckpointingPolicy` follows
  and which a handler here would replace. The second is a current handler
  installed other than from Python, which Python cannot restore. The third is
  a thread other than the main one, where Python cannot handle signals.
  """
  requested = False

  def is_requested() -> bool:
    return requested

  previous = signal.getsignal(signal.SIGTERM)
  if (
      jax.process_count() > 1
      or previous is None
      or threading.current_thread() is not threading.main_thread()
  ):
    yield is_requested
    return

  def handle(signum, frame):
    # Python runs this in the main thread between bytecodes, possibly while
    # the main thread holds a lock, so it takes none.
    del signum, frame
    nonlocal requested
    requested = True
    signal.signal(signal.SIGTERM, previous)

  signal.signal(signal.SIGTERM, handle)
  try:
    yield is_requested
  finally:
    signal.signal(signal.SIGTERM, previous)
