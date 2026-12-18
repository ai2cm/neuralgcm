#!/usr/bin/env bash
# Submits a beaker job fine-tuning surface and top-of-atmosphere flux outputs onto the frozen plus-muon5e-4-pf48h-pfmix
# at step 25000: neuralgcm/plus/configs/pfmix_fluxes_frozen.yaml, whose header describes the run.
#
#   WANDB_USERNAME=... ai2/scripts/plus/train_fluxes_frozen.sh [--dry-run]
#   N_GPUS=4 WANDB_USERNAME=... ai2/scripts/plus/train_fluxes_frozen.sh ...   (GPUs of the job; 8 if unset)
#
# The run is named plus-muon5e-4-pf48h-pfmix-fluxops-frozen25k in the wandb project ai2cm/ngcm-plus, and trains on
# N_GPUS GPUs into gs://ngcm-intermediate/plus/runs/plus-muon5e-4-pf48h-pfmix-fluxops-frozen25k, from which it resumes,
# wandb run included, when beaker restarts it after preemption. Submitting it again also resumes its run there; delete
# the directory to start over.
#
# SMOKE=1 submits a smoke test instead: the config with its stages cut to 3 steps of 6 h and 3 of 24 h rollouts, the
# evaluations every 3 steps and checkpoints every 3 steps, into gs://ngcm-intermediate/plus/smoke/, without wandb or
# retries.
set -euo pipefail

DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
: "${WANDB_USERNAME:?set WANDB_USERNAME to the wandb user the run is attributed to}"
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"

CONFIG=neuralgcm/plus/configs/pfmix_fluxes_frozen.yaml
N_GPUS="${N_GPUS:-8}"
STAMP="$COMMIT-$(date -u +%Y%m%d-%H%M)"
NAME=plus-muon5e-4-pf48h-pfmix-fluxops-frozen25k
DESCRIPTION=""
RETRIES=5
OVERRIDES=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  NAME="$NAME-smoke"
  DESCRIPTION="Smoke test: "
  RETRIES=0
  # The shuffle buffer is 4 GiB rather than 20, filled in a fraction of the time.
  OVERRIDES+=(
    "experiment_dir=gs://ngcm-intermediate/plus/smoke/$NAME-$STAMP"
    wandb=null
    checkpoint_every=3
    keep_checkpoint_every=null
    "stages=[{steps: 3, rollout: 6h, target_interval: 6h}, {steps: 3, rollout: 24h, target_interval: 6h}]"
    evals.0.cadence=3
    data.shuffle_buffer_size=4294967296
  )
fi
OVERRIDE_FLAGS=(--remat all)
for override in ${OVERRIDES[@]+"${OVERRIDES[@]}"}; do
  OVERRIDE_FLAGS+=(--override "$override")
done

# Beaker resumes a preempted job by default; --retries also restarts it after failures, such as NCCL errors.
gantry run "${GANTRY_ARGS[@]}" \
  --name "ngcm-$NAME-$STAMP" \
  --description "${DESCRIPTION}$CONFIG: flux operator trained on frozen plus-muon5e-4-pf48h-pfmix step 25000, on $N_GPUS GPUs (commit $COMMIT)" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --min-runtime 2h \
  --retries "$RETRIES" \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --env "WANDB_USERNAME=$WANDB_USERNAME" \
  $DRY_RUN \
  -- python ai2/scripts/plus/run_patched.py neuralgcm.plus.train "$CONFIG" "${OVERRIDE_FLAGS[@]}"
