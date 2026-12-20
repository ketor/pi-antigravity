#!/usr/bin/env bash
# Rebase the OMP maintenance branch, verify it, and deploy the bundled project extension.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
branch="${OMP_ANTIGRAVITY_BRANCH:-omp}"
cd "$repo"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "rebase-omp: working tree is dirty; commit or stash changes first" >&2
  git status --short
  exit 1
fi

git fetch upstream main
git switch "$branch"
if ! git rebase upstream/main; then
  echo "rebase-omp: resolve conflicts, run 'git rebase --continue', then rerun this script" >&2
  exit 1
fi

corepack yarn install --immutable
corepack yarn typecheck
corepack yarn lint
corepack yarn test
bun scripts/deploy-omp-project.mjs

cat <<EOF
Verified and deployed $branch.
Publish the rebased branch with:
  git push --force-with-lease origin $branch
EOF
