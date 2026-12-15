"""When checkpoints of training are saved, and which of them are kept."""

from __future__ import annotations

from collections.abc import Generator, Sequence
import contextlib
import dataclasses
import signal
import threading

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
    save_after_seconds: Seconds after the latest checkpoint from which a
      checkpoint is also saved at the next step, if any, so that a run which
      stops loses about that much time at most. A checkpoint is then also
      saved at the first step of a run in a directory without checkpoints.
      Not saved while an earlier checkpoint is still being written.
  """

  save_every: int
  keep_every: int | None = None
  boundaries: Sequence[int] = ()
  save_after_seconds: int | None = None

  def save_policy(self) -> ocp.checkpoint_managers.SaveDecisionPolicy:
    """Returns the policy deciding whether a checkpoint is saved at a step.

    Besides the steps of this schedule, a checkpoint is saved when orbax
    detects a preemption, which it does only for multi-process runs
    initialized by `jax.distributed`. `termination_requests` covers other runs.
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
            save_decision_policy=self.save_policy(),
            preservation_policy=ocp.checkpoint_managers.AnyPreservationPolicy(
                kept
            ),
        ),
    )


class TrainingInterrupted(Exception):
  """Training stopped before its last step, on a request to terminate."""


@contextlib.contextmanager
def termination_requests() -> Generator[threading.Event]:
  """Yields an event set when the process is asked to terminate by SIGTERM.

  Within the context, SIGTERM sets the event rather than ending the process,
  so that training can save a checkpoint and stop at its next step. Cluster
  managers commonly send SIGTERM some time before they kill a preempted job.
  The previous handler of SIGTERM is restored on exit.

  Python handles signals in the main thread only. In another thread, the
  event is never set and SIGTERM is left to its current handler.
  """
  requested = threading.Event()
  if threading.current_thread() is not threading.main_thread():
    yield requested
    return
  previous = signal.signal(
      signal.SIGTERM, lambda signum, frame: requested.set()
  )
  try:
    yield requested
  finally:
    signal.signal(signal.SIGTERM, previous)
