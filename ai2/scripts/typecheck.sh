#!/usr/bin/env bash
# Run pyrefly and fail only on type errors that are new relative to a base ref.
#
# Usage: ai2/scripts/typecheck.sh [BASE_REF]   (default: origin/main)
#
# Upstream isn't pyrefly-clean in our environment, so we don't keep a baseline
# file (it would go stale with every upstream merge). Instead, this checks out
# the merge base of BASE_REF and HEAD in a temporary worktree, records its
# errors as the baseline (using HEAD's pyrefly.toml), and checks HEAD against
# it. Baseline entries ignore line numbers, so moved code doesn't count as new
# (nor does a copy of an existing error in the same file at the same column).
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
pyrefly=${PYREFLY:-uvx pyrefly@1.5.3}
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
cp "$root/pyrefly.toml" "$tmp/base/pyrefly.toml"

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

(cd "$tmp/base" && $pyrefly check --python-interpreter-path "$python" \
  --baseline "$tmp/baseline.json" --update-baseline --summary=none) \
  >/dev/null 2>&1 || true
[[ -s $tmp/baseline.json ]] || { echo "Failed to compute the baseline." >&2; exit 1; }

cd "$root"
$pyrefly check --python-interpreter-path "$python" --baseline "$tmp/baseline.json"
