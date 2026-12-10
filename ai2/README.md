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
| `.pre-commit-config.yaml` | Fork-only formatting and lint hooks (see [Linting](#linting)). |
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

```bash
make lint   # runs every hook on all files
```

`make lint` fixes what it can; review and commit the changes. With
`pre-commit install` (see [Setup](#setup)) the hooks also run on staged files
at each commit. CI (`ai2-pre-commit`) runs `make lint` on every PR.

Upstream's code doesn't all pass these hooks, and reformatting it here would
conflict with upstream merges and add noise to upstream PRs. So the config
excludes `neuralgcm/legacy/`, `external/`, and an explicit list of the other
upstream files that fail. Excluded files are never reformatted, including when
you edit them. If an upstream sync PR fails the check, add the new failing
files to that list in the sync PR rather than reformatting them; if upstream
later fixes a file, remove it from the list.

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
  --workspace ai2/ngcm --budget ai2/atec-climate --gpus 1 \
  -- python -m <your.module> ...
```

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

Some dependencies we change faster than their upstream can review. For those,
`external/<name>/` holds a plain copy of the upstream repository's files
instead of a submodule. We change the copy here, in ordinary PRs, beside the
code that uses the changes, and later offer each change upstream from a branch
on the repository's [ai2cm](https://github.com/ai2cm) fork. Once upstream
merges a change, it drops out of our copy. The examples below use fesom-jax,
copied into `external/fesom_jax/`.

[`ai2/scripts/sync_directory.py`](scripts/sync_directory.py) keeps a copy and
its upstream in step, in both directions.
[`ai2/synced_directories.toml`](synced_directories.toml) records, for each
copy, its directory, the upstream repository, the ai2cm fork, and the upstream
commit the copy is based on. The copy is always that commit plus our changes,
so our changes are exactly the difference between the two. The fork's `main`
only mirrors upstream: it keeps every commit a copy has been based on, and
nothing of ours is merged into it.

### Overview

1. **Copy a repository in once** with `make sync_directory`.
2. **Change the copy** in PRs to this repository, like any other code.
3. **Offer a change upstream** whenever it is ready, before or after its PR
   here merges: `make export_directory` turns the PR's commits into a branch
   on the fork, and you open the upstream PR from that branch.
4. **Take upstream changes**, including ours once upstream has merged them, by
   syncing the copy to a newer upstream commit with `make sync_directory`.

`make check_directories` checks each copy and lists the changes it carries
relative to upstream; CI runs it on every PR. `sync_directory` and
`export_directory ... --push` push to the ai2cm fork, so they need push access
to it.

### Adding a repository

Add a table to `ai2/synced_directories.toml` with an empty `commit`:

```toml
[fesom_jax]
directory = "external/fesom_jax"
upstream = "https://github.com/koldunovn/fesom_jax.git"
fork = "https://github.com/ai2cm/fesom_jax.git"
fork_push = "git@github.com:ai2cm/fesom_jax.git"
branch = "main"
commit = ""
```

Then import the copy at the upstream commit you want, which is staged, not
committed:

```bash
make sync_directory SYNC_NAME=fesom_jax REV=d7e4e5d
```

To install it in the environment, add it to `ai2/pyproject.toml` as an
editable path source, as the submodules are, and run `make lock`.

### Changing the copy

Edit `external/fesom_jax/` on a branch and open a PR here as usual. Put
changes to the copy in commits of their own, with messages written for the
upstream project: those commits become the upstream PR's commits. A commit
that also changes files outside the copy is exported with only its changes to
the copy, but with its whole message.

### Offering a change upstream

```bash
make export_directory SYNC_NAME=fesom_jax EXPORT_ARGS="--pr 25"         # builds export-fesom_jax/pr-25
make export_directory SYNC_NAME=fesom_jax EXPORT_ARGS="--pr 25 --push"  # ...and pushes it to the fork
gh pr create --repo koldunovn/fesom_jax --base main --head ai2cm:export/pr-25
```

The script takes the commits of PR #25 that change the copy, from
`refs/pull/25/head`, so this works after the PR has been squash-merged and its
branch deleted. It turns them into patches with `git format-patch --relative`
and applies them to upstream's `main` with `git am`, keeping each commit's
author, date and message. `--branch` and `--commit` export a branch's commits
or single commits instead, and several sources can be combined (with
`--name`). If a commit doesn't apply, nothing is written or pushed.

Running the export again rebuilds the branch, so make changes asked for in the
upstream review here, and export again. The push replaces only what this
checkout last pushed to that branch: if someone pushed to it by hand, it stops
and says so.

### Taking upstream changes

```bash
make sync_directory SYNC_NAME=fesom_jax REV=main   # an upstream commit, branch or tag
```

This reapplies our changes to the new upstream commit with a 3-way merge,
fast-forwards the fork's `main` to that commit (it refuses anything else), and
records the commit in `ai2/synced_directories.toml`. Changes upstream has
merged drop out. The result is staged, not committed: review it, run
`make lock` if the copy's `pyproject.toml` changed, test, and open a PR.

A conflict is left marked in the files, as by `git merge`, and is resolved in
that PR. As in `git rebase`, the side after `<<<<<<< ours` is upstream's new
text and the side before `>>>>>>> theirs` is our change. If upstream deleted a
file we changed, or changed a file we deleted, the sync stops without changing
anything: bring our side in line first in a PR here, then sync again.

### Checking

`make check_directories` checks that each recorded commit is on its fork's
`main` and that no conflict markers are left, and lists the changes each copy
carries relative to upstream. CI runs it on every PR and adds that list to the
PR's summary.
