#!/usr/bin/env bash
# Submits a beaker job training one arm of the Muon pushforward sweep: neuralgcm/plus/configs/demo.yaml with Muon at
# peak learning rate 5e-4 for both its Muon and Adam groups, and a pushforward from stage 2 (24 h rollouts) on. Stage 1
# (6 h rollouts) has none.
#
# Every arm starts at step 2500, the start of stage 2, from the step-2500 checkpoint of the pf0 arm's first run
# (gs://ngcm-intermediate/plus/runs/plus-muon5e-4-pf0), whose stage 1 is that of every arm. Gradients are clipped to a
# global norm of 150 (MAX_GRAD_NORM below), and steps with a non-finite gradient are skipped. The pushforward of stage 2
# grows from 0 over its first 500 steps (in at most 8 levels, each compiling its own training step); stages 3-4 have
# their full pushforward from their start. In stages 2-4 each step has the pushforward with probability 0.5 and none
# otherwise, so that the initializer, whose initial state the pushforward computes without a gradient, keeps training.
# The first runs of the pf48h and pf120h arms, which switched to their full pushforward at step 2500 without clipping,
# went NaN about 250 steps later; the clipramp runs, with the pushforward on every step, left the initializer
# untrained from about step 2600 on, and their forecasts started far from the analysis.
#
#   WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh ARM [--dry-run]
#   N_GPUS=4 WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh ...   (GPUs of the job; 8 if unset)
#   OPTIMIZER=adam WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh ARM   (Adam arm; muon if unset)
#
# OPTIMIZER=adam trains the arm with Adam at learning rate 5e-4 (demo.yaml's optimizer, the settings of the legacy
# adam5e-4-full run) instead of Muon, named plus-adam5e-4-ARM-pfmix. No Adam stage 1 was kept, so it trains from
# scratch, stage 1 included; clipping and skipping non-finite steps apply from step 0.
#
# ARM is the pushforward of stages 2-4: pf0 (control), pf24h, pf48h or pf120h. The run is named
# plus-muon5e-4-ARM-pfmix in the wandb project ai2cm/ngcm-plus, and trains on N_GPUS GPUs (1, 2, 4 or 8, see
# train_demo.sh) into gs://ngcm-intermediate/plus/runs/plus-muon5e-4-ARM-pfmix, from which it resumes, wandb run
# included, when beaker restarts it after preemption. Submitting an arm again also resumes its run there; delete the
# directory to start over.
#
# Every 2,500 steps, at each kept checkpoint, the run's moving average of parameters is run freely for 366 days from
# ERA5 on 2020-01-01T00 with 6 ensemble members, forced by ERA5's sea surface (FreeRunEvalConfig in
# neuralgcm/plus/train.py), as the offline one-year stability test runs a checkpoint; its metrics are logged under
# eval_ema/free_run.*. FREE_RUN=0 leaves it out.
#
# SMOKE=1 submits a smoke test of the arm instead: the arm's config with its stages cut to the first two, the second of
# 5 steps (24 h rollouts after the arm's pushforward, ramped over its first 2 steps), started from the same checkpoint
# at step 2500, with every evaluation (loss, the 168 h eval and a 2-day free run) every 3 steps, and checkpoints every 3
# steps. It trains a new run into gs://ngcm-intermediate/plus/smoke/, without wandb or retries, and exits. The log names
# the collectives of each compiled evaluation rollout ("Evaluation rollout: compiled") and free run chunk; there should
# be none. Python tracebacks of every thread are logged every 10 minutes, to locate a hang.
#
#   SMOKE=1 CLUSTER=ai2/cm-droplet N_GPUS=4 WANDB_USERNAME=... ai2/scripts/plus/train_sweep.sh pf24h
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

OPTIMIZER="${OPTIMIZER:-muon}"
case "$OPTIMIZER" in
  muon|adam) ;;
  *) echo "ERROR: unknown OPTIMIZER $OPTIMIZER, expected muon or adam" >&2; exit 1 ;;
esac
N_GPUS="${N_GPUS:-8}"
STAMP="$COMMIT-$(date -u +%Y%m%d-%H%M)"
NAME="plus-${OPTIMIZER}5e-4-$ARM-pfmix"
OUT="gs://ngcm-intermediate/plus/runs/$NAME"
DESCRIPTION=""
FREE_RUN_EVAL="{name: free_run, cadence: 2500, members: 6, start: '2020-01-01T00', duration: 366d}"
PUSHFORWARD_STAGES=(1 2 3)
RAMP_STEPS=500
RETRIES=5
INIT_FROM="{checkpoint_dir: gs://ngcm-intermediate/plus/runs/plus-muon5e-4-pf0/checkpoints, step: 2500}"
# About 2.7 times the median pre-clip gradient norm of 50 stage-1 steps from the pf0 step-2500 checkpoint (56; max 84),
# and above every one of 50 steps of stage 2 from there without pushforward (max 73) or with 48 h of it (max 125).
MAX_GRAD_NORM=150.0
if [[ "$OPTIMIZER" == adam ]]; then
  INIT_FROM=""
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
  NAME="$NAME-smoke"
  OUT="gs://ngcm-intermediate/plus/smoke/$NAME-$STAMP"
  DESCRIPTION="Smoke test: "
  FREE_RUN_EVAL="{name: free_run, cadence: 3, members: 6, start: '2020-01-01T00', duration: 2d, chunk: 1d}"
  PUSHFORWARD_STAGES=(1)
  RAMP_STEPS=2
  RETRIES=0
fi

OVERRIDES=(
  "experiment_dir=$OUT"
  "wandb={entity: ai2cm, project: ngcm-plus, name: $NAME}"
  "optimizer.type=$OPTIMIZER"
  optimizer.learning_rate=5.0e-4
  "optimizer.max_grad_norm=$MAX_GRAD_NORM"
  optimizer.skip_non_finite=true
  keep_checkpoint_every=2500
)
if [[ "$OPTIMIZER" == muon ]]; then
  OVERRIDES+=(optimizer.muon_learning_rate=5.0e-4)
fi
if [[ -n "$INIT_FROM" ]]; then
  OVERRIDES+=("init_from=$INIT_FROM")
fi
# Without a checkpoint to start from, a smoke test's stage 1 is cut to 3 steps.
FROM="from Muon pf0 step 2500"
SMOKE_STAGE1_STEPS=2500
if [[ -z "$INIT_FROM" ]]; then
  FROM="from scratch"
  SMOKE_STAGE1_STEPS=3
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
  # The shuffle buffer is 4 GiB rather than 20, filled in a fraction of the time.
  OVERRIDES+=(
    wandb=null
    keep_checkpoint_every=null
    checkpoint_every=3
    "stages=[{steps: $SMOKE_STAGE1_STEPS, rollout: 6h, target_interval: 6h}, {steps: 5, rollout: 24h, target_interval: 6h}]"
    evals.0.cadence=3
    data.shuffle_buffer_size=4294967296
  )
fi
if [[ "${FREE_RUN:-1}" != 0 ]]; then
  OVERRIDES+=("free_run_evals=[$FREE_RUN_EVAL]")
fi
if [[ -n "$PUSHFORWARD" ]]; then
  for stage in "${PUSHFORWARD_STAGES[@]}"; do
    OVERRIDES+=("stages.$stage.pushforward=$PUSHFORWARD" "stages.$stage.pushforward_probability=0.5")
  done
  OVERRIDES+=("stages.${PUSHFORWARD_STAGES[0]}.pushforward_ramp_steps=$RAMP_STEPS")
fi
OVERRIDE_FLAGS=(--remat all)
if [[ "${SMOKE:-0}" == 1 ]]; then
  # Python tracebacks of every thread every 10 minutes, to locate a hang.
  OVERRIDE_FLAGS+=(--traceback_every 600)
fi
for override in "${OVERRIDES[@]}"; do
  OVERRIDE_FLAGS+=(--override "$override")
done

# Beaker resumes a preempted job by default; --retries also restarts it after failures, such as NCCL errors.
gantry run "${GANTRY_ARGS[@]}" \
  --name "ngcm-$NAME-$STAMP" \
  --description "${DESCRIPTION}neuralgcm/plus/configs/demo.yaml, ${OPTIMIZER} 5e-4, max_grad_norm $MAX_GRAD_NORM, pushforward ${PUSHFORWARD:-0} from stage 2${PUSHFORWARD:+ on half the steps, ramped over $RAMP_STEPS steps}, $FROM, on $N_GPUS GPUs (commit $COMMIT), output in $OUT" \
  --gpus "$N_GPUS" \
  --shared-memory 32GiB \
  --min-runtime 2h \
  --retries "$RETRIES" \
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa \
  --env "WANDB_USERNAME=$WANDB_USERNAME" \
  $DRY_RUN \
  -- python ai2/scripts/plus/run_patched.py neuralgcm.plus.train neuralgcm/plus/configs/demo.yaml "${OVERRIDE_FLAGS[@]}"
echo "output: $OUT"
