#!/usr/bin/env bash
# Reproduce the full benchmark from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -e . >/dev/null
echo "== per-domain eval =="
for cfg in configs/*.yaml; do
  python -m contextlift.cli eval --config "$cfg"
done
echo "== leaderboard =="
python -m contextlift.cli bench
