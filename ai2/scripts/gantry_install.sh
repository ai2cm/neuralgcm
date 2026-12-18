#!/usr/bin/env bash
# The install step of a Beaker job launched with gantry (for example
# evaluation/gantry_score_checkpoint.sh). Fetches the job's branch, so the
# commit gantry checked out shows as pushed in the wandb run's source record
# (ngcm_tools.provenance reads `git branch --remotes --contains HEAD`, and
# gantry's checkout has no remote branches), then installs this repository, its
# submodules and ai2/ngcm_tools onto the image's third-party packages.
# GIT_BRANCH is set by gantry.
set -euo pipefail
cd "$(dirname "$0")/../.."
git fetch -q origin "+refs/heads/${GIT_BRANCH:?}:refs/remotes/origin/${GIT_BRANCH}"
uv pip install --system --no-deps \
  -e external/coordax -e external/dinosaur -e external/terrax -e . -e ai2/ngcm_tools
