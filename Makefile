# Ai2 fork-only Makefile (never exported upstream). See ai2/README.md.

# Environment lives at the repo root so editors and `source .venv/bin/activate` find it.
export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
# uv finds its project by searching upward from the current directory. Always
# point it at ai2/ explicitly, including from inside a submodule, which has its
# own pyproject.toml.
UV_PROJECT := --project $(CURDIR)/ai2
# Tests run by `make test`, and extra pytest arguments, e.g.
#   make test TEST_PATH=neuralgcm/base PYTEST_ARGS="-x --durations 20"
TEST_PATH ?= neuralgcm
PYTEST_ARGS ?=
# Marker expression selecting tests for `make test`. By default tests marked
# slow are skipped; run only those with PYTEST_MARKERS=slow, or everything with
# PYTEST_MARKERS=.
PYTEST_MARKERS ?= not slow
# Parallelism goes through PYTEST_ADDOPTS rather than the command line: some
# dependencies' conftest.py files parse sys.argv as absl flags and reject -n.
PYTEST_XDIST ?= -n auto
export PYTEST_ADDOPTS := $(PYTEST_XDIST)
PYTHON ?= 3.12

# Deps-only image (see ai2/docker/Dockerfile). Its name includes a hash of the
# files that determine its contents, so ai2/latest_deps_only_image.txt can be
# checked against the current lockfile.
IMAGE ?= neuralgcm-deps-only
IMAGE_HASH = $(shell cat ai2/uv.lock ai2/docker/Dockerfile | sha256sum | cut -c1-12)
BEAKER_WORKSPACE ?= ai2/ngcm
IMAGE_BUILD_DIR := build/deps-only-image

# pre-commit hooks (see .pre-commit-config.yaml). Keep the version in step with
# the `uv tool install` line in ai2/README.md.
PRE_COMMIT ?= uvx pre-commit@4.7.0
LINT_ARGS ?=

# pyrefly, run by `make typecheck`: the version upstream runs, which its
# settings in pyproject.toml are aligned with.
PYREFLY ?= uvx pyrefly@1.4.0

.PHONY: submodules venv lock test test_ai2 test_coordax test_dinosaur test_terrax test_fesom_jax test_deps test_all export_upstream lint typecheck \
	sync_directory export_directory check_directories build_deps_only_image check_deps_only_image

submodules:
	git submodule update --init --recursive

# Create or update .venv exactly as pinned by ai2/uv.lock.
venv: submodules
	uv sync $(UV_PROJECT) --locked --python $(PYTHON)

# Re-resolve ai2/uv.lock, e.g. after bumping a submodule or editing a pyproject.toml.
lock:
	uv lock $(UV_PROJECT)

test:
	uv run $(UV_PROJECT) --locked pytest -m '$(PYTEST_MARKERS)' $(PYTEST_ARGS) $(TEST_PATH)

# Tests for the fork tooling in ai2/scripts.
test_ai2:
	uv run $(UV_PROJECT) --locked pytest $(PYTEST_ARGS) ai2/scripts

# Run the dependencies' own test suites against this environment. We cd into
# each one so pytest uses that package's own rootdir and conftest.py.
test_coordax:
	cd external/coordax && uv run $(UV_PROJECT) --locked pytest $(PYTEST_ARGS) coordax

test_dinosaur:
	cd external/dinosaur && uv run $(UV_PROJECT) --locked pytest $(PYTEST_ARGS) dinosaur --ignore=dinosaur/pipelines

test_terrax:
	cd external/terrax && uv run $(UV_PROJECT) --locked pytest $(PYTEST_ARGS) terrax

# fesom-jax's `ci` group (the tests its own CI runs), plus the tests our changes
# to the copy add to its other groups, minus tests that cannot pass here: the
# tke tests pinned to jax 0.10.1, the restart and snapshot tests, which need
# zarr 2 (see ai2/pyproject.toml), and two tests that compare differently
# compiled programs for exact equality, whose results differ in the last bits
# (relative differences of 1e-14 and below) since jax 0.12.
FESOM_JAX_ADDED_TESTS := \
	fesom_jax/tests/test_traced_first_step.py \
	fesom_jax/tests/test_precision.py::test_run_config_precision \
	fesom_jax/tests/test_precision.py::test_accepted_single_step_has_no_implicit_promotion \
	fesom_jax/tests/test_precision.py::test_accepted_single_step_dtypes_and_finite \
	fesom_jax/tests/test_precision.py::test_single_step_refuses_kpp \
	fesom_jax/tests/test_iteration_barriers.py \
	fesom_jax/tests/test_uv_tendency.py \
	fesom_jax/tests/test_ts_tendency.py \
	fesom_jax/tests/test_ice_tendency.py \
	fesom_jax/tests/test_prescribed_fluxes.py \
	fesom_jax/tests/test_air_heights.py
FESOM_JAX_DESELECT := \
	fesom_jax/tests/test_tke_cuts.py::test_no_cuts_traces_the_pinned_core_program \
	fesom_jax/tests/test_tke_cuts_pi.py::test_no_cuts_traces_the_pinned_mixing_tke_program \
	fesom_jax/tests/test_tke_candidates.py::test_off_is_none_and_the_pinned_core_program \
	fesom_jax/tests/test_tke_candidates_pi.py::test_mixing_state_off_is_the_pinned_mixing_tke_program \
	fesom_jax/tests/test_restart.py::test_full_state_roundtrip_same_P \
	fesom_jax/tests/test_restart.py::test_no_leaf_dropped \
	fesom_jax/tests/test_restart.py::test_restart_folded_layout_roundtrip \
	fesom_jax/tests/test_stream_output.py::test_write_snapshot_writes_when_due \
	fesom_jax/tests/test_tke_candidates.py::test_n2_cut_limits \
	'fesom_jax/tests/test_iteration_barriers.py::test_the_switch_adds_barriers_and_keeps_the_values[FESOM_BULK_ITER_BARRIER]'
test_fesom_jax:
	cd external/fesom_jax && FILES=$$(awk 'NF && $$1 !~ /^#/ && $$1=="ci" {print $$2}' scripts/runs/suite_groups.txt) && \
		uv run $(UV_PROJECT) --locked pytest $(PYTEST_ARGS) $(addprefix --deselect ,$(FESOM_JAX_DESELECT)) $$FILES $(FESOM_JAX_ADDED_TESTS)

test_deps: test_coordax test_dinosaur test_terrax test_fesom_jax

test_all: test test_ai2 test_deps

# Run the pre-commit hooks on all files, fixing what they can.
lint:
	$(PRE_COMMIT) run --all-files $(LINT_ARGS)

# Fail on any pyrefly type error, under upstream's settings in pyproject.toml
# (see ai2/README.md). Needs .venv. The dependency submodules are editable
# installs, which pyrefly doesn't resolve through site-packages, so they are
# passed as search paths.
typecheck:
	@test -x .venv/bin/python || { echo ".venv not found; run 'make venv' first (or skip this check once with 'SKIP=pyrefly git commit ...')." >&2; exit 1; }
	$(PYREFLY) check --python-interpreter-path .venv/bin/python \
	  --search-path . --search-path external/coordax \
	  --search-path external/dinosaur --search-path external/terrax

# Build export/<BRANCH> for an upstream PR from fork branch BRANCH.
# See ai2/README.md. Add EXPORT_ARGS=--push to push it to origin.
export_upstream:
	@test -n "$(BRANCH)" || { echo "usage: make export_upstream BRANCH=<branch> [EXPORT_ARGS=--push]"; exit 1; }
	python3 ai2/scripts/export_upstream.py $(BRANCH) $(EXPORT_ARGS)

# Directories holding a copy of another repository (ai2/synced_directories.toml;
# see ai2/README.md). Move a copy onto another upstream commit, keeping our
# changes (staged, not committed). Fast-forwards the repository's ai2cm fork to
# that commit.
sync_directory:
	@test -n "$(SYNC_NAME)" -a -n "$(REV)" || { echo "usage: make sync_directory SYNC_NAME=<name> REV=<upstream commit, branch or tag>"; exit 1; }
	python3 ai2/scripts/sync_directory.py sync $(SYNC_NAME) $(REV)

# Build export-<SYNC_NAME>/<name> for an upstream PR from PRs, branches or
# commits of this repository, e.g. EXPORT_ARGS="--pr 25 --push".
export_directory:
	@test -n "$(SYNC_NAME)" -a -n "$(EXPORT_ARGS)" || { echo 'usage: make export_directory SYNC_NAME=<name> EXPORT_ARGS="--pr <n> [--push]"'; exit 1; }
	python3 ai2/scripts/sync_directory.py export $(SYNC_NAME) $(EXPORT_ARGS)

# Check every synced directory (or just SYNC_NAME) and list the changes it carries.
check_directories:
	python3 ai2/scripts/sync_directory.py check $(SYNC_NAME)

# Build the deps-only image, upload it to Beaker, and record its name in
# ai2/latest_deps_only_image.txt (commit that file). Needs docker and beaker.
build_deps_only_image:
	mkdir -p $(IMAGE_BUILD_DIR)
	uv export $(UV_PROJECT) --frozen --no-emit-local --group cuda \
		--no-hashes --no-header --no-annotate -o $(IMAGE_BUILD_DIR)/requirements.txt
	DOCKER_BUILDKIT=1 docker build --platform=linux/amd64 -f ai2/docker/Dockerfile \
		-t $(IMAGE):$(IMAGE_HASH) --target deps-only $(IMAGE_BUILD_DIR)
	# Older beaker CLIs default to a Docker API version that Docker >= 29 rejects.
	DOCKER_API_VERSION=$${DOCKER_API_VERSION:-1.44} \
		beaker image create $(IMAGE):$(IMAGE_HASH) --name $(IMAGE)-$(IMAGE_HASH) --workspace $(BEAKER_WORKSPACE)
	echo "$$(beaker account whoami --format json | jq -r '.[0].name')/$(IMAGE)-$(IMAGE_HASH)" \
		> ai2/latest_deps_only_image.txt

# Fail if ai2/latest_deps_only_image.txt was built from a different lockfile or Dockerfile.
check_deps_only_image:
	@grep -q -- '-$(IMAGE_HASH)$$' ai2/latest_deps_only_image.txt 2>/dev/null || { \
		echo "ai2/latest_deps_only_image.txt is missing or stale for ai2/uv.lock +"; \
		echo "ai2/docker/Dockerfile (expected suffix -$(IMAGE_HASH))."; \
		echo "Run 'make build_deps_only_image' and commit the result."; exit 1; }
	@echo "Deps-only image up to date: $$(cat ai2/latest_deps_only_image.txt)"
