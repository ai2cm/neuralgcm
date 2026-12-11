#!/usr/bin/env bash
# Submits era5_flux_6h.py to beaker with gantry as a CPU-only job: the deps-only image in
# ai2/latest_deps_only_image.txt, with this repository cloned at the current commit (which must be pushed).
#
#   ai2/scripts/data/gantry_era5_flux_6h.sh NAME -- ERA5_FLUX_6H_ARGS...
#   DRY_RUN=1 ...                              print gantry's spec without submitting
#   SCRIPT=era5_flux_6h_verify.py ...          run another script in ai2/scripts/data (default era5_flux_6h.py)
#   CPUS=32 MEMORY=128GiB ...                  resources (default 16 CPUs, 64GiB)
#   PRIORITY=normal MIN_RUNTIME=4h ...         beaker priority (default low) and the runtime guaranteed before
#                                              preemption (default 1h); a preempted build resumes when rerun
#
# The arguments after -- go to the script, e.g.
#
#   ... pilot -- --output gs://ngcm-intermediate/datasets/era5_surface/..._pilot.zarr \
#       --start 2020-01-01 --stop 2020-01-31T18 --check --workers 8
#
# Always ai2/cm-cloud (GCP us-central1, where ARCO-ERA5 and gs://ngcm-intermediate live), workspace ai2/ngcm.
set -euo pipefail
USAGE="usage: gantry_era5_flux_6h.sh NAME -- ARGS..."
NAME="${1:?$USAGE}"
shift
if [[ $# -gt 0 && "$1" == -- ]]; then shift; fi
if [[ $# -eq 0 ]]; then echo "ERROR: give era5_flux_6h.py its arguments after --; $USAGE" >&2; exit 1; fi

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: uncommitted changes; gantry runs the pushed commit" >&2; exit 1
fi
if [[ -z "$(git branch --remotes --contains HEAD)" ]]; then
  echo "ERROR: $(git rev-parse --short HEAD) is on no remote branch; push it first" >&2; exit 1
fi

args=(
  --name "era5-flux-6h-$NAME"
  --task-name main
  --description "ERA5 6-hour-mean flux store: $NAME (commit $(git rev-parse --short HEAD))"
  --beaker-image "$(cat "$ROOT/ai2/latest_deps_only_image.txt")"
  --workspace ai2/ngcm
  --cluster ai2/cm-cloud
  --priority "${PRIORITY:-low}"
  --min-runtime "${MIN_RUNTIME:-1h}"
  --budget ai2/atec-climate
  --gh-token-secret github-token-ngcm-beaker-clone
  --cpus "${CPUS:-16}"
  --memory "${MEMORY:-64GiB}"
  --env JAX_PLATFORMS=cpu
  --env GIT_SHA="$(git rev-parse HEAD)"
  --system-python
  --install "uv pip install --system --no-deps -e external/coordax -e external/dinosaur -e external/terrax -e ."
  --yes
)
if [[ -n "${DRY_RUN:-}" ]]; then args+=(--dry-run); fi
gantry run "${args[@]}" -- python "ai2/scripts/data/${SCRIPT:-era5_flux_6h.py}" "$@"
