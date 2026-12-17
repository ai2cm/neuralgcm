#!/usr/bin/env bash
# Submits a checkpoint's scoring (score_checkpoint.py) to beaker with gantry: the deps-only image in
# ai2/latest_deps_only_image.txt, this repository cloned at the current commit (which must be pushed), and
# gantry_install_scoring.sh installing it, its submodules and ai2/ngcm_tools onto the image.
#
#   WANDB_USERNAME=you ai2/scripts/atmosphere/gantry_score_checkpoint.sh NAME OUTPUT_DIR -- SCORE_CHECKPOINT_ARGS...
#   DRY_RUN=1 ...                                     print gantry's spec without submitting
#   PRIORITY=normal MIN_RUNTIME=4h ...                beaker priority (default low) and the runtime guaranteed
#                                                     before preemption (default 2h)
#   CLUSTERS=ai2/cm-nimbus ...                        the clusters it may run on (default ai2/cm-droplet ai2/cm-nimbus)
#
# NAME names the beaker experiment and the wandb run (ai2cm/ngcm-era5, or WANDB_ENTITY/WANDB_PROJECT); WANDB_USERNAME
# attributes the run to you, since the key (wandb-api-key-ai2cm-sa) is a service account's. OUTPUT_DIR receives the
# scores, under gs://ngcm-intermediate/baseline/scoring/. The arguments after -- go to score_checkpoint.py and name
# the model, e.g.
#
#   ... demo-batch2-seed42-step17000 gs://ngcm-intermediate/baseline/scoring/demo-batch2-seed42-step17000 -- \
#       --checkpoints-dir gs://ngcm-intermediate/baseline/2026-11-30-NeuralGCM-demo-batch2/demo-batch2-seed42/checkpoints \
#       --step 17000 --group demo-batch2-seed42
#   ... plus-muon5e-4-pf0-clipramp-step25000 gs://ngcm-intermediate/baseline/scoring/plus-muon5e-4-pf0-clipramp-step25000 -- \
#       --plus-checkpoints-dir gs://ngcm-intermediate/plus/runs/plus-muon5e-4-pf0-clipramp/checkpoints --step 25000
#   ... google-stochastic_precip_2_8_deg gs://ngcm-intermediate/baseline/scoring/google-stochastic_precip_2_8_deg -- \
#       --released gs://neuralgcm/models/v1_precip/stochastic_precip_2_8_deg.pkl
#   ... google-v2.0_coupled_atm_ocean_1_4_deg gs://ngcm-intermediate/baseline/scoring/google-v2.0_coupled_atm_ocean_1_4_deg -- \
#       --released-v2 gs://neuralgcm/models/v2.0_coupled_atm_ocean_1_4_deg
#
# Always ai2/cm-droplet (L4) or ai2/cm-nimbus (H100), the former ai2/cm-cloud; workspace ai2/ngcm, one GPU.
set -euo pipefail
USAGE="usage: gantry_score_checkpoint.sh NAME OUTPUT_DIR -- ARGS..."
NAME="${1:?$USAGE}"
OUTPUT_DIR="${2:?$USAGE}"
shift 2
if [[ $# -gt 0 && "$1" == -- ]]; then shift; fi
if [[ $# -eq 0 ]]; then echo "ERROR: give score_checkpoint.py the model to score after --; $USAGE" >&2; exit 1; fi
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
  --name "ngcm-score-$NAME"
  --task-name main
  --description "NeuralGCM checkpoint scoring: $NAME (commit $(git rev-parse --short HEAD))"
  --beaker-image "$(cat "$ROOT/ai2/latest_deps_only_image.txt")"
  --workspace ai2/ngcm
  --priority "${PRIORITY:-low}"
  --min-runtime "${MIN_RUNTIME:-2h}"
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
  python ai2/scripts/atmosphere/score_checkpoint.py "$OUTPUT_DIR" \
    --wandb-entity "${WANDB_ENTITY:-ai2cm}" --wandb-project "${WANDB_PROJECT:-ngcm-era5}" --name "$NAME" "$@"
