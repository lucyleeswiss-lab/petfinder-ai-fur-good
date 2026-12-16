#!/usr/bin/env bash
# Push this repository to GitHub once the (empty, public) repository exists.
#
# Why a manual step: Pickle's GitHub connection is a GitHub App installation, and creating a
# repository with it returns 403 "Resource not accessible by integration". The account
# lucyleeswiss-lab has password sign-in disabled (Google/passkey), so creating the repository
# from an automated browser session needs the account owner's verification.
#
# One-time setup (owner, ~30 seconds):
#   1. Open https://github.com/new
#   2. Repository name: petfinder-ai-fur-good
#   3. Visibility: Public. Do NOT add a README, .gitignore or license (this repo already has them).
#   4. Create repository.
#
# Then run, from the repository root:
#   bash scripts/push_to_github.sh
set -euo pipefail

REPO="${REPO:-lucyleeswiss-lab/petfinder-ai-fur-good}"
BRANCH="${BRANCH:-main}"

git rev-parse --is-inside-work-tree >/dev/null

if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "https://github.com/${REPO}.git"
fi

git branch -M "$BRANCH"

# gh carries the connection credentials; fall back to a plain push if the credential helper
# already covers github.com.
if command -v gh >/dev/null 2>&1; then
  gh auth setup-git || true
fi

git push -u origin "$BRANCH"
echo "pushed to https://github.com/${REPO}"
