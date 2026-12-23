#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q
bash scripts/run_server.sh "${1:-configs/toy.yaml}" --continue
