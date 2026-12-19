#!/usr/bin/env bash
# Submits a beaker job training neuralgcm/plus/configs/demo.yaml, the YAML equivalent of
# neuralgcm/training/ngcm_2_0/demo_hybrid_atmosphere_config.py. Its model data must have been written by
# make_demo_model_data.sh.
#
#   ai2/scripts/plus/train_demo.sh N_GPUS [--timing] [--dry-run]
#   MEM_FRACTION=0.95 ai2/scripts/plus/train_demo.sh ...   (jax's GPU memory share; jax's default if unset)
#
# --timing runs 100 steps of each stage, with a 4 GiB shuffle buffer, an evaluation every 50 steps and batches of 1
# sample per GPU of the batch axis, to time the stages and evaluations.
#
# train.py shards the demo's ensembles of 2 over 2 GPUs if N_GPUS is even, and batches over the rest of the GPUs, so
# the config's batches of 4 samples need N_GPUS of 1, 2, 4 or 8. Rollouts are rematerialized, as in the demo.
#
# Losses and evaluations are logged to the wandb project ai2cm/ngcm-plus, in a run named like the job.
#
# The job trains into its results directory, $RESULTS_DIR, which gantry mounts at /results: training checkpoints in
# train_checkpoints/<step>, and inference checkpoints of those preserved for good, at stage ends and every
# checkpoints.preserve_every steps, in inference_checkpoints/<step>. A job that Beaker resumes after preemption runs this
# command again, and train.py resumes from the latest training checkpoint there: one it saved on
# SIGTERM, which the job forwards to it, or else the latest scheduled one. That Beaker keeps the results directory
# when it resumes a job is how ACE relies on it, not tested here, nor is that Beaker sends SIGTERM and leaves time
# for a step and a checkpoint before killing the job. When training exits other than on SIGTERM, the job copies the
# results directory to OUT, under gs://ngcm-intermediate/plus/runs/. After SIGTERM it skips the copy, which may not
# finish before the job is killed and is not needed to resume. Training runs in its own process group, so that it gets
# SIGTERM once whether Beaker signals the job's shell or its process group.
set -euo pipefail

N_GPUS="${1:?usage: train_demo.sh N_GPUS [--timing] [--dry-run]}"
shift
TIMING=""
DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --timing) TIMING=1 ;;
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"
MEM_FRACTION="${MEM_FRACTION:-}"

NAME="ngcm-plus-demo${TIMING:+-timing}-${N_GPUS}gpu${MEM_FRACTION:+-mem$MEM_FRACTION}-$COMMIT-$(date -u +%Y%m%d-%H%M)"
OUT="gs://ngcm-intermediate/plus/runs/$NAME"

OVERRIDES=("wandb={entity: ai2cm, project: ngcm-plus, name: $NAME}")
if [[ -n "$TIMING" ]]; then
  # The batch axis has the GPUs not sharding ensembles of 2.
  BATCH_GPUS=$((N_GPUS % 2 ? N_GPUS : N_GPUS / 2))
  OVERRIDES+=(stages.{0,1,2,3}.steps=100 data.shuffle_buffer_size=4294967296 evals.0.cadence=50
    data.batch_size=$BATCH_GPUS evals.0.batch_size=$BATCH_GPUS)
fi
OVERRIDE_FLAGS=(--remat all)
for override in "${OVERRIDES[@]}"; do
  OVERRIDE_FLAGS+=(--override "$override")
done

gantry run "${GANTRY_ARGS[@]}" \
  --name "$NAME" \
  --description "neuralgcm/plus/configs/demo.yaml${TIMING:+, 100 steps per stage,} on $N_GPUS GPUs (commit $COMMIT), output in $OUT" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  ${MEM_FRACTION:+--env XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM_FRACTION} \
  $DRY_RUN \
  -- bash -c '
    out="$1"; shift
    run="${RESULTS_DIR:?gantry sets RESULTS_DIR to the results directory of the job}"
    command -v setsid >/dev/null || { echo "ERROR: setsid, of util-linux, is not installed" >&2; exit 1; }
    # In the background, so that this shell can forward SIGTERM to training, and in its own process group, so that
    # training gets SIGTERM once, from this shell, whether Beaker signals this shell or its process group: training
    # takes a second SIGTERM as a request to end at once. A background job of a shell without job control is not a
    # process group leader, so setsid runs python in place, as process $!.
    setsid python -m neuralgcm.plus.train neuralgcm/plus/configs/demo.yaml --override "experiment_dir=$run" "$@" &
    pid=$!
    trap "kill -TERM $pid 2>/dev/null" TERM
    # A trapped signal ends wait early, so wait until training has exited, then for its status.
    while kill -0 "$pid" 2>/dev/null; do wait "$pid"; done
    wait "$pid"; status=$?
    if (( status == 143 )); then
      echo "Training stopped on SIGTERM; not copying $run to $out." >&2
    else
      python -c "import fsspec, sys; fsspec.filesystem(\"gs\").put(sys.argv[1] + \"/\", sys.argv[2] + \"/\", recursive=True)" "$run" "$out"
    fi
    exit $status
  ' train "$OUT" "${OVERRIDE_FLAGS[@]}"
echo "output: $OUT"
