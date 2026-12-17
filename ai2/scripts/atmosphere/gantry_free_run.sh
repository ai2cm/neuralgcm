#!/usr/bin/env bash
# Submits a checkpoint's free run (free_run.py) to beaker with gantry: the deps-only image in
# ai2/latest_deps_only_image.txt, this repository cloned at the current commit (which must be pushed), and
# gantry_install_scoring.sh installing it, its submodules and ai2/ngcm_tools onto the image.
#
#   WANDB_USERNAME=you ai2/scripts/atmosphere/gantry_free_run.sh NAME OUTPUT_DIR -- FREE_RUN_ARGS...
#   DRY_RUN=1 ...                                     print gantry's spec without submitting
#   PRIORITY=normal MIN_RUNTIME=6h ...                beaker priority (default low) and the runtime guaranteed
#                                                     before preemption (default 3h, MIN_RUNTIME_DEFAULT)
#   CLUSTERS=ai2/cm-nimbus ...                        the clusters it may run on (default ai2/cm-droplet ai2/cm-nimbus)
#
# NAME names the beaker experiment (ngcm-freerun-NAME) and the wandb run (ai2cm/ngcm-era5, or
# WANDB_ENTITY/WANDB_PROJECT); WANDB_USERNAME attributes the run to you, since the key (wandb-api-key-ai2cm-sa) is a
# service account's. OUTPUT_DIR receives the time series, maps and summary.json, under
# gs://ngcm-intermediate/baseline/free_run/. The arguments after -- go to free_run.py and name the model, e.g.
#
#   ... muon5e-4-full-step20000 gs://ngcm-intermediate/baseline/free_run/muon5e-4-full-step20000 -- \
#       --checkpoints-dir gs://ngcm-intermediate/baseline/2026-12-04-NeuralGCM-muon-full/muon5e-4-full/checkpoints \
#       --step 20000
#   ... google-stochastic_precip_2_8_deg gs://ngcm-intermediate/baseline/free_run/google-stochastic_precip_2_8_deg -- \
#       --released gs://neuralgcm/models/v1_precip/stochastic_precip_2_8_deg.pkl
#   ... google-v2-10yr-seed0 gs://ngcm-intermediate/baseline/free_run/google-v2-10yr-seed0 -- \
#       --released-v2 gs://neuralgcm/models/v2.0_coupled_atm_ocean_1_4_deg --start 2016-01-01T00 --days 3653 --seeds 0
#
# Runs on ai2/cm-nimbus (1x H100 nodes) or ai2/cm-droplet (4x L4 nodes, 24 GB each), whichever has a GPU free,
# workspace ai2/ngcm, one GPU. Beaker resumes a preempted job by running it again, and free_run.py then carries each
# seed on from its last saved chunk (OUTPUT_DIR/seed{N}/progress.pkl), so a preemption costs at most a chunk
# (--chunk-days) and the job's start-up. MIN_RUNTIME therefore need only cover a few chunks; a longer one keeps a job
# from being preempted, and from paying for start-ups, more often than it need be.
set -euo pipefail
# Scoring jobs on an L4 ran a demo-config checkpoint's 7-day forecasts at about 0.35 s per 6 h step, data loading
# included, so a seed-year (1464 steps) takes about 9 min and 6 of them, with a year of ERA5 read once, about 1 h;
# 3h leaves room for compilation, a slower model and a slower node.
MIN_RUNTIME_DEFAULT=3h
USAGE="usage: gantry_free_run.sh NAME OUTPUT_DIR -- ARGS..."
NAME="${1:?$USAGE}"
OUTPUT_DIR="${2:?$USAGE}"
shift 2
if [[ $# -gt 0 && "$1" == -- ]]; then shift; fi
if [[ $# -eq 0 ]]; then echo "ERROR: give free_run.py the model to run after --; $USAGE" >&2; exit 1; fi
: "${WANDB_USERNAME:?set WANDB_USERNAME to your wandb username}"

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: uncommitted changes; gantry runs the pushed commit" >&2; exit 1
fi
if [[ -z "$(git branch --remotes --contains HEAD)" ]]; then
  echo "ERROR: $(git rev-parse --short HEAD) is on no remote branch; push it first" >&2; exit 1
fi

args=(
  --name "ngcm-freerun-$NAME"
  --task-name main
  --description "NeuralGCM free run: $NAME (commit $(git rev-parse --short HEAD))"
  --beaker-image "$(cat "$ROOT/ai2/latest_deps_only_image.txt")"
  --workspace ai2/ngcm
  --priority "${PRIORITY:-low}"
  --min-runtime "${MIN_RUNTIME:-$MIN_RUNTIME_DEFAULT}"
  --budget ai2/atec-climate
  --gh-token-secret github-token-ngcm-beaker-clone
  --env-secret WANDB_API_KEY=wandb-api-key-ai2cm-sa
  --env WANDB_USERNAME="$WANDB_USERNAME"
  --env XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
  --env TEST_TMPDIR=/tmp/absl
  --gpus 1
  --shared-memory 16GiB
  --system-python
  --install "bash ai2/scripts/atmosphere/gantry_install_scoring.sh"  # a command: gantry sources a bare script path, breaking its $0
  --yes
)
for cluster in ${CLUSTERS:-ai2/cm-droplet ai2/cm-nimbus}; do args+=(--cluster "$cluster"); done
if [[ -n "${DRY_RUN:-}" ]]; then args+=(--dry-run); fi
gantry run "${args[@]}" -- \
  python ai2/scripts/atmosphere/free_run.py "$OUTPUT_DIR" \
    --wandb-entity "${WANDB_ENTITY:-ai2cm}" --wandb-project "${WANDB_PROJECT:-ngcm-era5}" --name "$NAME" "$@"
