#!/usr/bin/env bash
# Starts a new demo-config training run from another run's checkpoint: copies checkpoint STEP of SOURCE (a run's
# checkpoints/ directory) into GCS_DIR/checkpoints/ and writes GCS_DIR's root checkpoint metadata, then submits GCS_DIR
# with gantry_train_demo_config.sh, which resumes from that checkpoint: its parameters, optimizer state and data
# position.
# SOURCE is only read. GCS_DIR is a new directory, so the run is a new wandb run (the id is kept in
# GCS_DIR/wandb_run_id); a later submission with the same GCS_DIR (after a preemption) resumes from GCS_DIR's latest
# checkpoint and copies nothing.
#
#   WANDB_USERNAME=you ai2/scripts/atmosphere/resume_demo_config.sh NAME SOURCE STEP GCS_DIR [N_GPUS] [-- TRAIN_ARGS...]
#   DRY_RUN=1 ...                    copy and write nothing; print how the root metadata compares and gantry's spec
#   RESTORE_METADATA_ONLY=1 ...      only rewrite and check GCS_DIR's checkpoints/metadata/_ROOT_METADATA
#
# e.g. the Muon run, resumed from step 20,000 with its learning rate decaying linearly to 0 by step 25,000:
#
#   ... resume_demo_config.sh muon5e-4-from20000-decay \
#       gs://ngcm-intermediate/baseline/2026-12-04-NeuralGCM-muon-full/muon5e-4-full/checkpoints 020000 \
#       gs://ngcm-intermediate/baseline/2026-12-04-NeuralGCM-muon-full/muon5e-4-from20000-decay 8 -- \
#       --overrides '{"ensemble_shards": 1, "batch_size_per_device": 2, "learning_rate": 5e-4,
#                     "lr_warmup_steps": 2000, "muon_learning_rate": 5e-4, "lr_final_decay_steps": [20000, 25000]}'
#
# STEP is the checkpoint's directory name (zero-padded, e.g. 020000). The overrides must give the source run's model
# parameters and optimizer, or the checkpoint will not restore; settings that hold no variables, such as
# level_taper, may differ.
#
# _ROOT_METADATA (the model config that scoring and free runs build the model from) is written by
# write_root_metadata.py from this commit's demo config with the overrides in TRAIN_ARGS, not copied from SOURCE, so
# that it records a model change such as level_taper; it prints how that config compares to SOURCE's. It needs this
# repository's environment (PYTHON, default python; e.g. PYTHON=.venv/bin/python). Every start of a job deletes
# _ROOT_METADATA: terrax's CheckpointManager sets cleanup_tmp_directories, and on gs:// orbax takes any folder in
# checkpoints/ without a commit_success.txt, metadata/ included, for an unfinished checkpoint and removes it, while
# the manager, finding the file still there, skips rewriting it. Run with RESTORE_METADATA_ONLY=1 and the same
# arguments once the run has ended, before scoring its checkpoints.
set -euo pipefail
USAGE="usage: resume_demo_config.sh NAME SOURCE STEP GCS_DIR [N_GPUS] [-- ARGS...]"
NAME="${1:?$USAGE}"
SOURCE="${2:?$USAGE}"
STEP="${3:?$USAGE}"
GCS_DIR="${4:?$USAGE}"
shift 4
SOURCE="${SOURCE%/}"
GCS_DIR="${GCS_DIR%/}"
ROOT_METADATA=metadata/_ROOT_METADATA
# the arguments for train_demo_config.py: those after [N_GPUS] --
TRAIN_ARGS=("$@")
if [[ ${#TRAIN_ARGS[@]} -gt 0 && "${TRAIN_ARGS[0]}" != -- ]]; then TRAIN_ARGS=("${TRAIN_ARGS[@]:1}"); fi
if [[ ${#TRAIN_ARGS[@]} -gt 0 && "${TRAIN_ARGS[0]}" == -- ]]; then TRAIN_ARGS=("${TRAIN_ARGS[@]:1}"); fi

if [[ "$GCS_DIR/checkpoints" == "$SOURCE" || "$GCS_DIR" == "$SOURCE" ]]; then
  echo "ERROR: GCS_DIR must be a new directory, not the source run's" >&2; exit 1
fi

exists() { gcloud storage ls "$1" >/dev/null 2>&1; }

restore_root_metadata() {
  "${PYTHON:-python}" "$(dirname "$0")/write_root_metadata.py" "$GCS_DIR" --compare-to "$SOURCE/$ROOT_METADATA" \
    ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}
  if ! exists "$GCS_DIR/checkpoints/$ROOT_METADATA"; then
    echo "ERROR: $GCS_DIR/checkpoints/$ROOT_METADATA is missing after writing it" >&2; exit 1
  fi
  echo "found $GCS_DIR/checkpoints/$ROOT_METADATA"
}

if [[ -n "${RESTORE_METADATA_ONLY:-}" ]]; then
  restore_root_metadata; exit 0
fi

# checked before copying anything; gantry_train_demo_config.sh checks again
if [[ -n "$(git status --porcelain)" || -z "$(git branch --remotes --contains HEAD)" ]]; then
  echo "ERROR: commit and push first; gantry runs the pushed commit" >&2; exit 1
fi
for path in "$SOURCE/$STEP/commit_success.txt" "$SOURCE/$ROOT_METADATA"; do
  if ! exists "$path"; then echo "ERROR: no $path" >&2; exit 1; fi
done

if ! exists "$GCS_DIR/checkpoints/"; then
  if [[ -n "${DRY_RUN:-}" ]]; then
    echo "would copy $SOURCE/$STEP to $GCS_DIR/checkpoints/"
    "${PYTHON:-python}" "$(dirname "$0")/write_root_metadata.py" "$GCS_DIR" --dry-run \
      --compare-to "$SOURCE/$ROOT_METADATA" ${TRAIN_ARGS[@]+"${TRAIN_ARGS[@]}"}
  else
    gcloud storage cp -r "$SOURCE/$STEP" "$GCS_DIR/checkpoints/"
    restore_root_metadata
    # without its commit file orbax would delete the copied step as unfinished and train from scratch
    if ! exists "$GCS_DIR/checkpoints/$STEP/commit_success.txt"; then
      echo "ERROR: $GCS_DIR/checkpoints/$STEP/commit_success.txt is missing after copying" >&2; exit 1
    fi
  fi
else
  echo "$GCS_DIR/checkpoints/ exists: resuming from its latest checkpoint, copying nothing"
fi

"$(dirname "$0")/gantry_train_demo_config.sh" "$NAME" "$GCS_DIR" "$@"
echo "output: $GCS_DIR"
