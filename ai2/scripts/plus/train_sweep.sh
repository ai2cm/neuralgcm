#!/usr/bin/env bash
# Submits a beaker job training one arm of the Muon pushforward sweep: neuralgcm/plus/configs/demo.yaml with Muon at
# peak learning rate 5e-4 for both its Muon and Adam groups, and a pushforward from stage 2 (24 h rollouts) on. Stage 1
# (6 h rollouts) has none.
#
#   WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh ARM [--dry-run]
#   N_GPUS=4 WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh ...   (GPUs of the job; 8 if unset)
#
# ARM is the pushforward of stages 2-4: pf0 (control), pf24h, pf48h or pf120h. The run is named plus-muon5e-4-ARM in
# the wandb project ai2cm/ngcm-plus, and trains on N_GPUS GPUs (1, 2, 4 or 8, see train_demo.sh) into
# gs://ngcm-intermediate/plus/runs/plus-muon5e-4-ARM, from which it resumes, wandb run included, when beaker restarts
# it after preemption. Submitting an arm again also resumes its run there; delete the directory to start over.
#
# Every 2,500 steps, at each kept checkpoint, the run's moving average of parameters is run freely for 366 days from
# ERA5 on 2020-01-01T00 with 6 ensemble members, forced by ERA5's sea surface (FreeRunEvalConfig in
# neuralgcm/plus/train.py), as the offline one-year stability test runs a checkpoint; its metrics are logged under
# eval_ema/free_run.*. FREE_RUN=0 leaves it out.
set -euo pipefail

ARM="${1:?usage: train_sweep.sh ARM [--dry-run]}"
shift
DRY_RUN=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=--dry-run ;;
    *) echo "ERROR: unknown argument $arg" >&2; exit 1 ;;
  esac
done
case "$ARM" in
  pf0) PUSHFORWARD="" ;;
  pf24h|pf48h|pf120h) PUSHFORWARD="${ARM#pf}" ;;
  *) echo "ERROR: unknown arm $ARM, expected pf0, pf24h, pf48h or pf120h" >&2; exit 1 ;;
esac
: "${WANDB_USERNAME:?set WANDB_USERNAME to the wandb user the run is attributed to}"
source "$(dirname "${BASH_SOURCE[0]}")/gantry_common.sh"

N_GPUS="${N_GPUS:-8}"
NAME="plus-muon5e-4-$ARM"
OUT="gs://ngcm-intermediate/plus/runs/$NAME"

OVERRIDES=(
  "experiment_dir=$OUT"
  "wandb={entity: ai2cm, project: ngcm-plus, name: $NAME}"
  optimizer.type=muon
  optimizer.learning_rate=5.0e-4
  optimizer.muon_learning_rate=5.0e-4
  keep_checkpoint_every=2500
)
if [[ "${FREE_RUN:-1}" != 0 ]]; then
  OVERRIDES+=("free_run_evals=[{name: free_run, cadence: 2500, members: 6, start: '2020-01-01T00', duration: 366d}]")
fi
if [[ -n "$PUSHFORWARD" ]]; then
  OVERRIDES+=(stages.{1,2,3}.pushforward=$PUSHFORWARD)
fi
OVERRIDE_FLAGS=(--remat "{step_policy: remat, observe_policy: remat, process_policy: remat}")
for override in "${OVERRIDES[@]}"; do
  OVERRIDE_FLAGS+=(--override "$override")
done

# Beaker resumes a preempted job by default; --retries also restarts it after failures, such as NCCL errors.
gantry run "${GANTRY_ARGS[@]}" \
  --name "ngcm-$NAME-$COMMIT-$(date -u +%Y%m%d-%H%M)" \
  --description "neuralgcm/plus/configs/demo.yaml, Muon 5e-4, pushforward ${PUSHFORWARD:-0} from stage 2, on $N_GPUS GPUs (commit $COMMIT), output in $OUT" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --min-runtime 2h \
  --retries 5 \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --env "WANDB_USERNAME=$WANDB_USERNAME" \
  $DRY_RUN \
  -- python -m neuralgcm.plus.train neuralgcm/plus/configs/demo.yaml "${OVERRIDE_FLAGS[@]}"
echo "output: $OUT"
