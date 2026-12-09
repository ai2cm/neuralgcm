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
| `external/{coordax,dinosaur,terrax}` | Submodules of the [ai2cm](https://github.com/ai2cm) forks of NeuralGCM's dependencies. |
| `ai2/` | Fork-only tooling: the dev environment (`pyproject.toml`, `uv.lock`), `scripts/` and docs. |
| `Makefile` | Fork-only entry point for common tasks. |
| `.pre-commit-config.yaml`, `pyrefly.toml` | Fork-only formatting, lint and type-checking configuration (see [Linting](#linting)). |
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
uv tool install pre-commit && pre-commit install   # optional, see Linting
```

The last line matters once an `upstream` remote exists (the export script adds
one): without it, `gh pr create` and similar commands may target
`neuralgcm/neuralgcm` instead of this fork.

`.venv` contains neuralgcm and the three submodules as editable installs, so
edits under `external/` take effect immediately.

After pulling, run `make venv` again (it also updates submodules). After
bumping a submodule or changing any `pyproject.toml`, run `make lock` and
commit the updated `ai2/uv.lock`.

## Testing

```bash
make test        # neuralgcm tests (pytest -n auto)
make test_deps   # coordax, dinosaur and terrax test suites
make test_all    # both
```

Choose tests with `TEST_PATH` and pass extra pytest arguments with
`PYTEST_ARGS`, e.g. `make test TEST_PATH=neuralgcm/base PYTEST_ARGS=-x`.
Tests run in parallel (`pytest -n auto`); set `PYTEST_XDIST=` to run serially.

## Linting

[`.pre-commit-config.yaml`](../.pre-commit-config.yaml) formats Python with
[pyink](https://github.com/google/pyink) (Google's fork of black) using the
settings closest to upstream's, and runs some basic file checks.
`neuralgcm/legacy/` and `external/` are excluded.

Upstream's code doesn't all match any formatter configuration, and
reformatting files we didn't change would conflict with upstream merges and
add noise to upstream PRs. So the hooks only ever run on changed files, never
with `--all-files`:

```bash
make lint   # files changed since the merge base with origin/main
```

`make lint` fixes what it can; review and commit the changes. With
`pre-commit install` (see [Setup](#setup)) the hooks also run on staged files
at each commit. Note that pyink formats whole files, so editing a file that
isn't already formatted may reformat lines you didn't touch.

### Type checking

Upstream annotates code for [pyrefly](https://pyrefly.org/), but in our
environment `neuralgcm/` (excluding `legacy/`) still has a couple of hundred
pyrefly errors. So we only fail on new ones:

```bash
make typecheck   # pyrefly errors not present at the merge base with origin/main
```

[`ai2/scripts/typecheck.sh`](scripts/typecheck.sh) checks out the merge base
in a temporary worktree, records its errors as a baseline (using the current
[`pyrefly.toml`](../pyrefly.toml)), and checks your working tree against it.
Baseline matching ignores line numbers, so moving code doesn't count as a new
error. It needs `.venv` (`make venv`).

CI (`ai2-pre-commit`) runs both checks on each PR, except on upstream sync PRs.

## Running on Beaker

[`ai2/docker/Dockerfile`](docker/Dockerfile) builds a *deps-only* image (as in
[ai2cm/ace](https://github.com/ai2cm/ace)): every third-party dependency pinned
by `ai2/uv.lock`, with CUDA 12 jax, but not neuralgcm or the submodules. Jobs
install those from their git checkout, so the image only changes when
third-party dependencies do, and a job is fully pinned by one commit of this
repository. The current image is named in
[`ai2/latest_deps_only_image.txt`](latest_deps_only_image.txt).

With [gantry](https://github.com/allenai/beaker-gantry) (which checks out
submodules), from a pushed commit:

```bash
gantry run \
  --beaker-image "$(cat ai2/latest_deps_only_image.txt)" \
  --system-python \
  --install "uv pip install --system --no-deps -e external/coordax -e external/dinosaur -e external/terrax -e ." \
  --workspace ai2/climate-titan --budget ai2/atec-climate --gpus 1 \
  -- python -m <your.module> ...
```

When `ai2/uv.lock` or the Dockerfile changes, CI fails until the image is
rebuilt: run `make build_deps_only_image` (needs docker and the beaker CLI; set
`BEAKER_WORKSPACE` to override `ai2/climate-titan`) and commit the updated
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
