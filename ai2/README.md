# Ai2 fork of NeuralGCM

This repository ([ai2cm/neuralgcm](https://github.com/ai2cm/neuralgcm)) is
Ai2's development fork of [neuralgcm/neuralgcm](https://github.com/neuralgcm/neuralgcm).
We develop here and contribute improvements upstream periodically.

Upstream is mirrored from Google's internal monorepo by Copybara: commits on
upstream `main` carry a `PiperOrigin-RevId` trailer, and an accepted upstream
PR comes back as a *new* commit (possibly modified during Google's internal
review), not as our original commit. We therefore merge upstream into our
`main`; we never rebase `main`.

## Layout

| Path | What |
| --- | --- |
| `neuralgcm/`, `docs/`, ... | Upstream code. Changes here are exported upstream. |
| `neuralgcm/ocean/` | Fork-only: the ocean model, built on fesom-jax, which upstream does not depend on. Code tied to fesom-jax goes in `fesom/`; code that could apply to other data or models stays at the top. |
| `external/{coordax,dinosaur,terrax}` | Submodules of the [ai2cm](https://github.com/ai2cm) forks of NeuralGCM's dependencies. |
| `external/fesom_jax` | A copy of [fesom-jax](https://github.com/koldunovn/fesom_jax), synced with it (see [Directories synced with other repositories](#directories-synced-with-other-repositories)). |
| `ai2/` | Fork-only tooling: the dev environment (`pyproject.toml`, `uv.lock`), `scripts/` and docs. |
| `Makefile` | Fork-only entry point for common tasks. |
| `.pre-commit-config.yaml` | Fork-only pre-commit hooks for formatting, lint and type checking; the pyink and pyrefly settings themselves are upstream's, in `pyproject.toml` (see [Linting](#linting)). |
| `ai2/synced_directories.toml` | Directories in `external/` that hold a copy of another repository rather than a submodule (see [Directories synced with other repositories](#directories-synced-with-other-repositories)). |
| `ai2/docker/`, `ai2/latest_deps_only_image.txt` | The deps-only Beaker image and the name of its current build. |
| `.github/fork-only-paths` | Paths never exported upstream (see below). |

The dependency forks' `main` branches mirror upstream; we make changes to them
directly upstream. A submodule must only ever point at a commit reachable from
its fork's `main` (or another protected branch), so that old checkouts of this
repository stay reproducible.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules git@github.com:ai2cm/neuralgcm.git
cd neuralgcm
make venv              # creates .venv exactly as pinned by ai2/uv.lock
source .venv/bin/activate
gh repo set-default ai2cm/neuralgcm
uv tool install pre-commit==4.7.0 && pre-commit install   # optional, see Linting
```

The last line matters once an `upstream` remote exists (the export script adds
one): without it, `gh pr create` and similar commands may target
`neuralgcm/neuralgcm` instead of this fork.

`.venv` contains neuralgcm and the packages in `external/` as editable
installs, so edits under `external/` take effect immediately.

After pulling, run `make venv` again (it also updates submodules). After
bumping a submodule or changing any `pyproject.toml`, run `make lock` and
commit the updated `ai2/uv.lock`.

## Testing

```bash
make test        # neuralgcm tests (pytest -n auto), except slow ones
make test_deps   # coordax, dinosaur, terrax and fesom-jax test suites
make test_all    # both
```

Choose tests with `TEST_PATH` and pass extra pytest arguments with
`PYTEST_ARGS`, e.g. `make test TEST_PATH=neuralgcm/base PYTEST_ARGS=-x`.
Tests run in parallel (`pytest -n auto`); set `PYTEST_XDIST=` to run serially.
Tests marked `@pytest.mark.slow` (e.g. the end-to-end training run of the demo
config) are skipped by default: run only them with `make test
PYTEST_MARKERS=slow`, or everything with `make test PYTEST_MARKERS=`. CI runs
them in a separate job.

CI enforces the marker: its main test job passes `--enforce-fast-timeout`,
which fails any test not marked slow that takes over 60 s
(`FAST_TEST_TIMEOUT_SECONDS` in `conftest.py`). Speed such a test up or mark
it slow. The limit is off locally, where wall-clock time depends on machine
load.

## Linting

[`.pre-commit-config.yaml`](../.pre-commit-config.yaml) formats Python with
[pyink](https://github.com/google/pyink) (Google's fork of black), runs some
basic file checks, and checks for new pyrefly errors (see
[Type checking](#type-checking)). pyink reads upstream's settings from
`[tool.pyink]` in [`pyproject.toml`](../pyproject.toml), which match the
formatter upstream uses internally; don't pass it other settings here.

```bash
make lint   # runs every hook on all files
```

`make lint` fixes what it can; review and commit the changes. With
`pre-commit install` (see [Setup](#setup)) the hooks also run on staged files
at each commit. CI (`ai2-pre-commit`) runs `make lint` on every PR, skipping
the pyrefly hook, which has its own CI job.

Upstream formats its Python files with those settings, apart from
`neuralgcm/legacy/`, so they pass as they are. The config excludes
`neuralgcm/legacy/`, `external/`, and an explicit list of the few other
upstream files that still fail a hook (one that the public pyink formats
differently from upstream's internal formatter, and one that doesn't end in
a newline): reformatting them here would conflict with upstream merges and
add noise to upstream PRs. Excluded files are never reformatted, including
when you edit them. If an upstream sync PR fails the check, add the new failing
files to that list in the sync PR rather than reformatting them; if upstream
later fixes a file, remove it from the list.

### Type checking

Upstream checks its code with [pyrefly](https://pyrefly.org/), configured in
`[tool.pyrefly]` in [`pyproject.toml`](../pyproject.toml) to match its
internal settings. We use those settings with one change, also offered
upstream: `project-excludes` covers all of `neuralgcm/legacy/`, where upstream
excludes only its `reference_code`, because the rest has about 160 errors in
our environment. There is no `pyrefly.toml` here, because pyrefly would use it
instead of `pyproject.toml`. What the fork needs on top is passed on the
command line by
[`ai2/scripts/typecheck.sh`](scripts/typecheck.sh):

- the version, pyrefly 1.4.0, which is the one upstream runs;
- `.venv`'s interpreter and the submodule sources as search paths.

A few errors remain in our environment under those settings, so we only fail
on new ones:

```bash
make typecheck   # pyrefly errors not present at the merge base with origin/main
```

The script checks out the merge base in a temporary worktree, records its
errors as a baseline (using the current `pyproject.toml`), and checks your
working tree against it.
Baseline matching ignores line numbers, so moving code doesn't count as a new
error; but nor does a copy of an existing error (same file, column, code and
message), e.g. a duplicated block of code. It needs `.venv` (`make venv`). Set
`TYPECHECK_BASE` to compare against another ref.

The `pyrefly-new-errors` pre-commit hook runs `make typecheck` (in `make lint`,
and at each commit if you ran `pre-commit install`) when a Python file,
`pyproject.toml` or the script changes, other than the excluded files listed
in `.pre-commit-config.yaml`; it takes a few seconds. (CI still catches errors in
those files, or from changes that don't trigger the hook, such as a lockfile
change.) At commit time pre-commit stashes unstaged changes first, so it checks
what you are committing, but untracked Python files under `neuralgcm/` are
checked too. On a branch stacked
on another PR, errors from the PRs below yours also count as new unless you set
`TYPECHECK_BASE` to the branch you are stacked on, e.g.
`export TYPECHECK_BASE=origin/<parent-branch>`. To skip it for one commit, use
`SKIP=pyrefly-new-errors git commit ...`.

CI (`ai2-pre-commit`) runs it on each PR against the PR's base branch, except
on upstream sync PRs.

## Running on Beaker

[`ai2/docker/Dockerfile`](docker/Dockerfile) builds a *deps-only* image (as in
[ai2cm/ace](https://github.com/ai2cm/ace)): every third-party dependency pinned
by `ai2/uv.lock`, with CUDA 12 jax, but not neuralgcm or the packages in
`external/`. Jobs install those from their git checkout, so the image only
changes when third-party dependencies do, and a job is fully pinned by one
commit of this repository. The current image is named in
[`ai2/latest_deps_only_image.txt`](latest_deps_only_image.txt).

With [gantry](https://github.com/allenai/beaker-gantry) (which checks out
submodules), from a pushed commit:

```bash
gantry run \
  --beaker-image "$(cat ai2/latest_deps_only_image.txt)" \
  --system-python \
  --install "uv pip install --system --no-deps -e external/coordax -e external/dinosaur -e external/terrax -e external/fesom_jax -e ." \
  --workspace ai2/ngcm --budget ai2/atec-climate --gpus 1 \
  -- python -m <your.module> ...
```

[`ai2/scripts/plus/`](scripts/plus/) launches such jobs for the demo
configuration of `neuralgcm/plus` (`neuralgcm/plus/configs/demo.yaml`) on
ai2/cm-nimbus: `make_demo_model_data.sh` writes its model data to GCS once, and
`train_demo.sh` trains it. `train_sweep.sh` trains the arms of a sweep of Muon
with pushforwards, each scoring its kept checkpoints with a one-year free run
(`FreeRunEvalConfig` in `neuralgcm/plus/train.py`). `free_run_smoke.sh` runs
only a 2-day free run of a fresh model on the same GPUs, in minutes, to check
the free run before a sweep needs it.

When `ai2/uv.lock` or the Dockerfile changes, CI fails until the image is
rebuilt: run `make build_deps_only_image` (needs docker and the beaker CLI; set
`BEAKER_WORKSPACE` to override `ai2/ngcm`) and commit the updated
`ai2/latest_deps_only_image.txt`. The image name ends in a hash of those two
files, which is what CI checks.

## Fork-only paths

[`.github/fork-only-paths`](../.github/fork-only-paths) lists paths whose
changes stay in this fork. It can include files that also exist upstream, such
as `README.md`: we can edit them freely on our `main`, and branches generated
for upstream PRs keep upstream's version of them.

## Contributing upstream

Upstream PRs are made from a branch generated from your fork branch, not from
the fork branch itself:

```bash
make export_upstream BRANCH=my-feature                     # builds export/my-feature
make export_upstream BRANCH=my-feature EXPORT_ARGS=--push  # ...and pushes it
gh pr create --repo neuralgcm/neuralgcm --base main --head ai2cm:export/my-feature
```

[`ai2/scripts/export_upstream.py`](scripts/export_upstream.py) (also usable
directly; see `--help`) starts from upstream `main` and replays each non-merge
commit on `my-feature` that isn't on our `main`, one at a time:

- Changes to fork-only paths are left out, so those files keep upstream's
  version. A commit that only touched fork-only paths is dropped.
- Author name, email, date and message are kept, so upstream history shows
  who wrote what. Each replayed commit gets an `Exported-From: <sha>` trailer.
- A commit whose changes are already upstream (e.g. it came back through
  Google's Copybara round trip) is skipped.
- If a commit doesn't apply, nothing is written: usually the feature depends on
  fork changes that aren't upstream yet, which need exporting first.

The script lists the files the branch changes relative to upstream. It warns
about commit authors outside `@allenai.org`, because Google's contribution
check matches commit author emails against the signed agreement. Use your
Ai2 address for work that will go upstream (`git config user.email`).

**Proposing a change to a fork-only file** (e.g. `README.md`): after
exporting, check out `export/my-feature`, commit the change there by hand, and
push. These hand-made commits (no `Exported-From` trailer) are kept: running the
export again rebuilds the branch on the latest upstream `main`, replays the
feature's commits, then replays the hand-made commits on top. Pushes use
`--force-with-lease`, since the branch is rebuilt each time.

Each PR's CI summary (the "fork tooling" job) lists which changed files would be
exported and which are fork-only.

## Directories synced with other repositories

A dependency we change faster than its upstream can review can be kept as a
plain copy in `external/<name>/` rather than a submodule, as
`external/fesom_jax/` is. We change the copy here in ordinary PRs, and offer
each change upstream from a branch on the repository's ai2cm fork.
[`ai2/synced_directories.toml`](synced_directories.toml) records each copy's
upstream, fork and the upstream commit it is based on; the copy is always that
commit plus our changes.

```bash
make sync_directory SYNC_NAME=fesom_jax REV=d7e4e5d    # import, or move onto another upstream commit
make export_directory SYNC_NAME=fesom_jax EXPORT_ARGS="--pr 25 --push"  # PR #25 as ai2cm:export/pr-25
gh pr create --repo koldunovn/fesom_jax --base main --head ai2cm:export/pr-25
make check_directories                                 # the changes each copy carries (CI runs this)
```

- To add a repository, add a table to `synced_directories.toml` with
  `commit = ""` (its comments list the keys) and sync it. To install and test
  it like the others, also add it to `ai2/pyproject.toml` as an editable
  source, add a `make test_<name>` target to `test_deps` and the CI
  `dependencies` matrix, and add `-e external/<name>` to the gantry
  `--install` lines here and in `ai2/docker/Dockerfile`.
- Put changes to a copy in commits of their own, with messages written for
  upstream. `export_directory` replays them onto upstream's `main` with
  `git format-patch --relative` and `git am`, keeping authors and messages,
  also after the PR here has been squash-merged.
- `sync_directory` reapplies our changes to the new upstream commit with a
  3-way merge and stages the result; changes upstream has merged drop out. In
  a conflict, `ours` is upstream's text and `theirs` is our change.
- `sync_directory`, and `export_directory` with `--push`, push to the ai2cm
  fork, whose `main` only mirrors upstream, so they need push access to it.
