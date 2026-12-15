#!/usr/bin/env bash
# Submits free_run_failure_anatomy.py to beaker with gantry as a CPU-only job: the deps-only image in
# ai2/latest_deps_only_image.txt, this repository cloned at the current commit (which must be pushed), and
# gantry_install_scoring.sh installing it, its submodules and ai2/ngcm_tools onto the image. The job reads the free
# runs' pre-failure windows and ERA5 from GCS and writes its outputs to OUTPUT_DIR, so nothing is copied locally.
#
#   ai2/scripts/atmosphere/gantry_free_run_failure_anatomy.sh NAME OUTPUT_DIR RUN_DIR... [-- ANATOMY_ARGS...]
#   DRY_RUN=1 ...                                     print gantry's spec without submitting
#   PRIORITY=normal MIN_RUNTIME=6h MEMORY=96GiB ...   beaker priority (default low), the runtime guaranteed before
#                                                     preemption (default 3h) and the memory requested (default 64GiB)
#
# NAME names the beaker experiment (ngcm-anatomy-NAME). OUTPUT_DIR and each RUN_DIR (free_run.py's OUTPUT_DIR, run
# with --save-state-before-failure) are gs:// paths. The arguments after -- go to free_run_failure_anatomy.py, e.g.
# --climatology with an earlier analysis's climatology.nc, so only the months it lacks are built:
#
#   ... muon gs://ngcm-intermediate/analysis/2026-12-14-free-run-failure-anatomy-muon \
#       gs://ngcm-intermediate/baseline/2026-12-14-NeuralGCM-free-run-failure-anatomy-muon/muon5e-4-full-step10000-anatomy \
#       -- --climatology gs://ngcm-intermediate/analysis/2026-12-14-free-run-failure-anatomy/climatology.nc
#
# Runs on ai2/cm-droplet (L4 nodes, 186 GB of host memory each), workspace ai2/ngcm, with no GPU. The windows are
# copied to the job's disk (~1.25 GB per seed at 30 days). Memory scales with the 6-hourly times across all windows:
# ERA5's envelope ratios at every one of them are held at once, several copies of ~9 MB per time, so 1,320 times (11
# seeds x 30 days) need about 100 GB.
set -euo pipefail
USAGE="usage: gantry_free_run_failure_anatomy.sh NAME OUTPUT_DIR RUN_DIR... [-- ARGS...]"
NAME="${1:?$USAGE}"
OUTPUT_DIR="${2:?$USAGE}"
shift 2
run_dirs=()
while [[ $# -gt 0 && "$1" != -- ]]; do run_dirs+=("$1"); shift; done
if [[ $# -gt 0 ]]; then shift; fi
if [[ ${#run_dirs[@]} -eq 0 ]]; then echo "ERROR: give at least one RUN_DIR; $USAGE" >&2; exit 1; fi

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: uncommitted changes; gantry runs the pushed commit" >&2; exit 1
fi
if [[ -z "$(git branch --remotes --contains HEAD)" ]]; then
  echo "ERROR: $(git rev-parse --short HEAD) is on no remote branch; push it first" >&2; exit 1
fi

args=(
  --name "ngcm-anatomy-$NAME"
  --task-name main
  --description "NeuralGCM free-run failure anatomy: $NAME (commit $(git rev-parse --short HEAD))"
  --beaker-image "$(cat "$ROOT/ai2/latest_deps_only_image.txt")"
  --workspace ai2/ngcm
  --cluster ai2/cm-droplet
  --priority "${PRIORITY:-low}"
  --min-runtime "${MIN_RUNTIME:-3h}"
  --budget ai2/atec-climate
  --gh-token-secret github-token-ngcm-beaker-clone
  --env JAX_PLATFORMS=cpu
  --env TEST_TMPDIR=/tmp/absl
  --cpus 8
  --memory "${MEMORY:-64GiB}"
  --shared-memory 16GiB
  --system-python
  --install "bash ai2/scripts/atmosphere/gantry_install_scoring.sh"  # a command: gantry sources a bare script path, breaking its $0
  --yes
)
if [[ -n "${DRY_RUN:-}" ]]; then args+=(--dry-run); fi
gantry run "${args[@]}" -- \
  python ai2/scripts/atmosphere/free_run_failure_anatomy.py "$OUTPUT_DIR" "${run_dirs[@]}" \
    --cache-dir /tmp/anatomy-cache "$@"
