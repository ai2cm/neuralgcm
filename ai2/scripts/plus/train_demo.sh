#!/usr/bin/env bash
# Submits a beaker job training neuralgcm/plus/configs/demo.yaml, the YAML equivalent of
# neuralgcm/training/ngcm_2_0/demo_hybrid_atmosphere_config.py. Its model data must have been written by
# make_demo_model_data.sh.
#
#   ai2/scripts/plus/train_demo.sh N_GPUS [--reference] [--timing] [--dry-run]
#   MEM_FRACTION=0.95 ai2/scripts/plus/train_demo.sh ...   (jax's GPU memory share; jax's default if unset)
#   XLA_FLAGS=... NCCL_DEBUG=WARN ai2/scripts/plus/train_demo.sh ...   (forwarded to the job if set, to debug GPUs)
#   NAME_SUFFIX=nocmdbuf ai2/scripts/plus/train_demo.sh ...   (appended to the job and wandb run name)
#   WANDB_USERNAME=you ai2/scripts/plus/train_demo.sh ...   (the wandb user the run is attributed to; BEAKER_USERNAME if
#                                                            unset, as in ace)
#
# --reference trains with neuralgcm/plus/reference_train.py, which builds terrax's LearnedParameterizationSpectralDycore
# and RolloutTrainer from the same YAML, instead of train.py, to compare the two.
#
# --timing runs 100 steps of each stage, with a 4 GiB shuffle buffer, an evaluation every 50 steps and batches of 1
# sample per GPU of the batch axis, to time the stages and evaluations.
#
# train.py shards the demo's ensembles of 2 over 2 GPUs if N_GPUS is even, and batches over the rest of the GPUs, so
# the config's batches of 4 samples need N_GPUS of 1, 2, 4 or 8. Rollouts are rematerialized, as in the demo.
#
# Both run through run_patched.py, with the runtime patches of the baseline demo training (PR #27's
# train_demo_config.py): matmul Fourier transforms, since XLA gathers the batch onto every GPU around FFTs, and
# terrax's rollouts vectorized with the batch outermost.
#
# Losses and evaluations are logged to the wandb project ai2cm/ngcm-plus, in a run named like the job.
#
# The job trains into /results, the beaker results dataset, which a job resumed after preemption keeps, so it resumes
# from its latest checkpoint and logs to the same wandb run, as ace's training jobs do. When training exits, the job
# copies /results to OUT, under gs://ngcm-intermediate/plus/runs/.
set -euo pipefail

N_GPUS="${1:?usage: train_demo.sh N_GPUS [--reference] [--timing] [--dry-run]}"
shift
TIMING=""
REFERENCE=""
DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --reference) REFERENCE=1 ;;
    --timing) TIMING=1 ;;
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"
MEM_FRACTION="${MEM_FRACTION:-}"
NAME_SUFFIX="${NAME_SUFFIX:-}"
WANDB_USERNAME="${WANDB_USERNAME:-${BEAKER_USERNAME:-}}"
: "${WANDB_USERNAME:?set WANDB_USERNAME (or BEAKER_USERNAME) to the wandb user the run is attributed to}"
ENV_FLAGS=()
for var in XLA_FLAGS NCCL_DEBUG; do
  if [[ -n "${!var:-}" ]]; then
    ENV_FLAGS+=(--env "$var=${!var}")
  fi
done

MODULE="neuralgcm.plus.${REFERENCE:+reference_}train"
NAME="ngcm-plus-demo${REFERENCE:+-reference}${TIMING:+-timing}-${N_GPUS}gpu${MEM_FRACTION:+-mem$MEM_FRACTION}${NAME_SUFFIX:+-$NAME_SUFFIX}-$COMMIT-$(date -u +%Y%m%d-%H%M)"
OUT="gs://ngcm-intermediate/plus/runs/$NAME"

OVERRIDES=(experiment_dir=/results "wandb={entity: ai2cm, project: ngcm-plus, name: $NAME}")
if [[ -n "$TIMING" ]]; then
  # The batch axis has the GPUs not sharding ensembles of 2.
  BATCH_GPUS=$((N_GPUS % 2 ? N_GPUS : N_GPUS / 2))
  OVERRIDES+=(stages.{0,1,2,3}.steps=100 data.shuffle_buffer_size=4294967296 evals.0.cadence=50
    data.batch_size=$BATCH_GPUS evals.0.batch_size=$BATCH_GPUS)
fi
OVERRIDE_FLAGS=(--remat "{step_policy: remat, observe_policy: remat, process_policy: remat}")
for override in "${OVERRIDES[@]}"; do
  OVERRIDE_FLAGS+=(--override "$override")
done

gantry run "${GANTRY_ARGS[@]}" \
  --name "$NAME" \
  --description "neuralgcm/plus/configs/demo.yaml with $MODULE${TIMING:+, 100 steps per stage,} on $N_GPUS GPUs (commit $COMMIT), output in $OUT" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --env "WANDB_USERNAME=$WANDB_USERNAME" \
  ${MEM_FRACTION:+--env XLA_PYTHON_CLIENT_MEM_FRACTION=$MEM_FRACTION} \
  "${ENV_FLAGS[@]}" \
  $DRY_RUN \
  -- bash -c '
    module="$1"; out="$2"; shift 2
    python ai2/scripts/plus/run_patched.py "$module" neuralgcm/plus/configs/demo.yaml "$@"; status=$?
    python -c "import fsspec, sys; fsspec.filesystem(\"gs\").put(\"/results/\", sys.argv[1] + \"/\", recursive=True)" "$out"
    exit $status
  ' train "$MODULE" "$OUT" "${OVERRIDE_FLAGS[@]}"
echo "output: $OUT"
