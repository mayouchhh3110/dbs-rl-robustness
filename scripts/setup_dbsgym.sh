#!/usr/bin/env bash
# Clone DBS-Gym at the exact commit used, then copy this project's code and raw results into it.
# Run from the root of this repository:  bash scripts/setup_dbsgym.sh
set -euo pipefail
COMMIT=aa0b10b9502e4f62dea755ce6468da024235c319
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
if [[ ! -d DBS-Gym ]]; then
  git clone https://github.com/NevVerVer/DBS-Gym.git DBS-Gym
fi
git -C DBS-Gym checkout -q "$COMMIT"
cp src/*.py DBS-Gym/
cp scripts/*.sh scripts/*.py DBS-Gym/ 2>/dev/null || true
rm -f DBS-Gym/setup_dbsgym.sh
mkdir -p DBS-Gym/data
cp -R results/raw/data/. DBS-Gym/data/
echo "Ready. Now: cd DBS-Gym  (then e.g. python analyze_all.py)"
