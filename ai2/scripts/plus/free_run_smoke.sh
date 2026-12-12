#!/usr/bin/env bash
# Submits a beaker job checking the inline free run of train_sweep.sh on the GPUs of a training job, in minutes: it
# calibrates a fresh model of neuralgcm/plus/configs/demo.yaml, runs it freely for 2 days from ERA5 on 2020-01-01T00
# with 6 ensemble members, in 2 chunks of 1 day, logs the metrics and exits (train.py --free_run_only). Nothing is
# trained, saved or logged to wandb.
#
#   ai2/scripts/plus/free_run_smoke.sh [--dry-run]
#   N_GPUS=4 ai2/scripts/plus/free_run_smoke.sh ...   (GPUs of the job; 8 if unset)
#   CLUSTER=ai2/cm-droplet N_GPUS=4 ai2/scripts/plus/free_run_smoke.sh ...   (cluster; ai2/cm-nimbus if unset)
#
# The log names the collectives of each compiled chunk ("Free run: compiled a chunk"); there should be none.
set -euo pipefail

DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"
# The cluster of gantry_common.sh, unless CLUSTER is set.
for i in "${!GANTRY_ARGS[@]}"; do
  if [[ "${GANTRY_ARGS[$i]}" == --cluster ]]; then
    GANTRY_ARGS[$((i + 1))]="${CLUSTER:-${GANTRY_ARGS[$((i + 1))]}}"
  fi
done

N_GPUS="${N_GPUS:-8}"
OVERRIDES=(
  experiment_dir=/tmp/free_run_smoke
  wandb=null
  "free_run_evals=[{name: free_run, cadence: 2500, members: 6, start: '2020-01-01T00', duration: 2d, chunk: 1d}]"
)
OVERRIDE_FLAGS=(--free_run_only --remat "{step_policy: remat, observe_policy: remat, process_policy: remat}")
for override in "${OVERRIDES[@]}"; do
  OVERRIDE_FLAGS+=(--override "$override")
done

gantry run "${GANTRY_ARGS[@]}" \
  --name "ngcm-free-run-smoke-$COMMIT-$(date -u +%Y%m%d-%H%M)" \
  --description "Free run smoke test of neuralgcm/plus/configs/demo.yaml: 2 days, 2 chunks, 6 members, on $N_GPUS GPUs (commit $COMMIT)" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --min-runtime 1h \
  $DRY_RUN \
  -- python -m neuralgcm.plus.train neuralgcm/plus/configs/demo.yaml "${OVERRIDE_FLAGS[@]}"
