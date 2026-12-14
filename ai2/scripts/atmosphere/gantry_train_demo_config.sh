#!/usr/bin/env bash
# Submits a demo-config training run (train_demo_config.py) to beaker with gantry: the deps-only image in
# ai2/latest_deps_only_image.txt, this repository cloned at the current commit (which must be pushed), and
# gantry_install_scoring.sh installing it, its submodules and ai2/ngcm_tools onto the image. A change to this
# repository's code needs only a push, not a new image.
#
#   WANDB_USERNAME=you ai2/scripts/atmosphere/gantry_train_demo_config.sh NAME GCS_DIR [N_GPUS] [-- TRAIN_ARGS...]
#   DRY_RUN=1 ...                                     print gantry's spec without submitting
#   PRIORITY=normal MIN_RUNTIME=4h ...                beaker priority (default low) and the runtime guaranteed
#                                                     before preemption (default 2h)
#   HOSTNAME_CONSTRAINT=h100-3d-b-... ...              run only on that node of ai2/cm-nimbus (`beaker cluster nodes
#                                                     ai2/cm-nimbus` lists them); N_GPUS must fit it
#
# NAME names the beaker experiment and the wandb run (ai2cm/ngcm-era5, or WANDB_ENTITY/WANDB_PROJECT); WANDB_USERNAME
# attributes the run to you, since the key (wandb-api-key-ai2cm-sa) is a service account's. GCS_DIR is the
# experiment directory: re-submitting with the same GCS_DIR resumes from its latest checkpoint and continues the same
# wandb run. N_GPUS defaults to 8. Arguments after -- go to train_demo_config.py, e.g. --overrides '{...}'.
# Always ai2/cm-nimbus, the former ai2/cm-cloud (CUDA 12 image: its nodes run driver 570), workspace ai2/ngcm.
set -euo pipefail
USAGE="usage: gantry_train_demo_config.sh NAME GCS_DIR [N_GPUS] [-- ARGS...]"
NAME="${1:?$USAGE}"
GCS_DIR="${2:?$USAGE}"
shift 2
N_GPUS=8
if [[ $# -gt 0 && "$1" != -- ]]; then N_GPUS="$1"; shift; fi
if [[ $# -gt 0 && "$1" == -- ]]; then shift; fi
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
  --name "ngcm-$NAME"
  --task-name main
  --description "NeuralGCM demo config: $NAME (commit $(git rev-parse --short HEAD))"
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
  --gpus "$N_GPUS"
  --shared-memory 64GiB
  --system-python
  --install "bash ai2/scripts/atmosphere/gantry_install_scoring.sh"  # a command: gantry sources a bare script path, breaking its $0
  --yes
)
# gantry takes a node or a cluster, not both
if [[ -n "${HOSTNAME_CONSTRAINT:-}" ]]; then
  [[ "$HOSTNAME_CONSTRAINT" == *.ngcm-plus.internal ]] || { echo "ERROR: $HOSTNAME_CONSTRAINT is not an ai2/cm-nimbus node" >&2; exit 1; }
  args+=(--hostname "$HOSTNAME_CONSTRAINT")
else
  args+=(--cluster ai2/cm-nimbus)
fi
if [[ -n "${DRY_RUN:-}" ]]; then args+=(--dry-run); fi
gantry run "${args[@]}" -- \
  python ai2/scripts/atmosphere/train_demo_config.py "$GCS_DIR" \
    --wandb-entity "${WANDB_ENTITY:-ai2cm}" --wandb-project "${WANDB_PROJECT:-ngcm-era5}" --wandb-name "$NAME" "$@"
