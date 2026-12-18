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
# train.py keeps the demo's ensembles of 2 on one GPU when the batches divide over all GPUs, and otherwise shards them
# over 2 GPUs, so the config's batches of 4 samples need N_GPUS of 1, 2, 4 or 8, and only 8 shard ensembles
# outside --timing runs. Rollouts are rematerialized, as in the demo.
#
# Losses and evaluations are logged to the wandb project ai2cm/ngcm-plus, in a run named like the job.
#
# train.py writes checkpoints with local paths only, so the job trains into /tmp/run and copies it to OUT, under
# gs://ngcm-intermediate/plus/runs/, when training exits. A preempted job therefore restarts from scratch.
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

OVERRIDES=(experiment_dir=/tmp/run "wandb={entity: ai2cm, project: ngcm-plus, name: $NAME}")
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
    python -m neuralgcm.plus.train neuralgcm/plus/configs/demo.yaml "$@"; status=$?
    python -c "import fsspec, sys; fsspec.filesystem(\"gs\").put(\"/tmp/run/\", sys.argv[1] + \"/\", recursive=True)" "$out"
    exit $status
  ' train "$OUT" "${OVERRIDE_FLAGS[@]}"
echo "output: $OUT"
