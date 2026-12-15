#!/usr/bin/env bash
# Bring this laptop's predictions up to date in one go:
#   1. pull the server's database   (scripts/pull-db.sh)
#   2. rebuild the derived tables   (real-fpl build-features)
#   3. retrain and write predictions (real-fpl train)
#
# Why all three, every time: a pull replaces the whole local database, including the
# derived tables (target_rows, predictions) built on this machine, so the pulled copy
# has stale or no predictions until steps 2 and 3 run again. Running them as one
# command means the UI never sees fresh data paired with old predictions.
#
# This never fetches from the FPL API: only the server fetches (see CLAUDE.md).
set -euo pipefail

# Resolve the repo from the script's own location, so it works from any directory.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

echo "==> 1/3 pulling the database from the server"
scripts/pull-db.sh

echo "==> 2/3 rebuilding derived tables"
uv run real-fpl build-features

echo "==> 3/3 training and writing predictions"
uv run real-fpl train
