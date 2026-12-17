# Settings shared by the gantry launch scripts in this directory; sourced, not run.
#
# Jobs run on ai2/cm-nimbus (H100s), or on the cluster CLUSTER names if set (e.g. ai2/cm-droplet, 4 L4s a node), in the
# deps-only image (jax for CUDA 12), installing this repository, its submodules and ai2/ngcm_tools from the commit gantry checks out.
# gantry refuses uncommitted changes and commits not on the remote, so a job runs exactly a pushed commit. Jobs read
# and write gs://ngcm-intermediate/ as the node's service account.

REPO_ROOT="$(git rev-parse --show-toplevel)"
GANTRY_ARGS=(
  --beaker-image "$(cat "$REPO_ROOT/ai2/latest_deps_only_image.txt")"
  --system-python
  --install "uv pip install --system --no-deps -e external/coordax -e external/dinosaur -e external/terrax -e . -e ai2/ngcm_tools"
  --workspace ai2/ngcm
  --budget ai2/atec-climate
  --cluster "${CLUSTER:-ai2/cm-nimbus}"
  --priority normal
  # absl writes its log files to --log_dir, which defaults to $TEST_TMPDIR.
  --env TEST_TMPDIR=/tmp/absl
  --yes
)
COMMIT="$(git rev-parse --short HEAD)"

gantry() {
  uvx --from beaker-gantry gantry "$@"
}
