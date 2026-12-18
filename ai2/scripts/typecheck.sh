#!/usr/bin/env bash
# Run pyrefly and fail only on type errors that are new relative to a base ref.
#
# Usage: ai2/scripts/typecheck.sh [BASE_REF]   (default: origin/main)
#
# Pyrefly reads upstream's settings from [tool.pyrefly] in pyproject.toml. We
# keep no pyrefly.toml of our own, which would take precedence over them;
# what the fork needs on top is passed on the command line (see below).
#
# Our environment still has a few errors under those settings, so this checks
# out the merge base of BASE_REF and HEAD in a temporary worktree, records its
# errors as the baseline (using the working tree's pyproject.toml), and checks
# HEAD against it. Baseline entries ignore line numbers, so moved code doesn't
# count as new (nor does a copy of an existing error in the same file at the
# same column).
#
# Needs .venv (`make venv`). Set PYREFLY to override the pyrefly command.
set -euo pipefail

# Git hooks (e.g. pre-commit) run with GIT_DIR and GIT_INDEX_FILE set to the
# calling repository's. Left set, the git commands below would apply to it
# instead: `worktree add` would overwrite the index being committed, and
# `submodule update` would repoint its submodules at the temporary worktree.
# shellcheck disable=SC2046
unset $(git rev-parse --local-env-vars)

base_ref=${1:-origin/main}
# The version upstream's settings are aligned with (see pyproject.toml).
pyrefly=${PYREFLY:-uvx pyrefly@1.4.0}
root=$(git rev-parse --show-toplevel)
python=$root/.venv/bin/python
[[ -x $python ]] || {
  echo "$python not found; run 'make venv' first (or skip this check once with" \
    "'SKIP=pyrefly-new-errors git commit ...')." >&2
  exit 1
}

tmp=$(mktemp -d)
cleanup() {
  git -C "$root" worktree remove --force "$tmp/base" >/dev/null 2>&1 || true
  rm -rf "$tmp"
}
trap cleanup EXIT

base=$(git -C "$root" merge-base "$base_ref" HEAD)
echo "Baseline: pyrefly errors at $(git -C "$root" log -1 --format='%h %s' "$base")"
git -C "$root" worktree add --quiet --detach "$tmp/base" "$base"
cp "$root/pyproject.toml" "$tmp/base/pyproject.toml"
# A base from before we dropped pyrefly.toml still has one.
rm -f "$tmp/base/pyrefly.toml"

# Reuse HEAD's submodule checkouts when the base pins the same commits (the
# usual case); otherwise check out the base's own.
for sub in $(git -C "$root" config -f .gitmodules --get-regexp '\.path$' | awk '{print $2}'); do
  base_sha=$(git -C "$root" rev-parse "$base:$sub")
  head_sha=$(git -C "$root/$sub" rev-parse HEAD)
  if [[ $base_sha == "$head_sha" ]]; then
    rmdir "$tmp/base/$sub" 2>/dev/null || true
    ln -s "$root/$sub" "$tmp/base/$sub"
  else
    git -C "$tmp/base" submodule update --init --quiet -- "$sub"
  fi
done

check_args=(
  --python-interpreter-path "$python"
  # The dependency submodules are editable installs, which pyrefly doesn't
  # resolve through site-packages; point it at their sources directly.
  --search-path . --search-path external/coordax
  --search-path external/dinosaur --search-path external/terrax
  # Excludes given here replace the ones in pyproject.toml instead of adding to
  # them, so the first repeats upstream's. The second is ours: upstream checks
  # neuralgcm/legacy (apart from its reference_code), which has about 160
  # errors in our environment.
  --project-excludes '**/*_test.py' --project-excludes 'neuralgcm/legacy/**'
)

(cd "$tmp/base" && $pyrefly check "${check_args[@]}" \
  --baseline "$tmp/baseline.json" --update-baseline --summary=none) \
  >/dev/null 2>&1 || true
[[ -s $tmp/baseline.json ]] || { echo "Failed to compute the baseline." >&2; exit 1; }

cd "$root"
$pyrefly check "${check_args[@]}" --baseline "$tmp/baseline.json"
