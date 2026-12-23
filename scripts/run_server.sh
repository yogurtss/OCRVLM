#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-configs/smoke.yaml}"
ocr-mech prepare --config "$profile"
ocr-mech run --config "$profile" --stage behavior
ocr-mech report --config "$profile"
python - "$profile" <<'PY'
import sys
from pathlib import Path
from ocr_mech.config import load
import pandas as pd
root = Path(load(sys.argv[1])["output_root"])
print(pd.read_parquet(root/"behavior/transcriptions.parquet")[["gt","output","exact"]].head(12).to_string())
print("Review baseline and overlays in", root)
PY
if [[ "${2:-}" != "--continue" ]]; then
    echo "After baseline review run bash scripts/run_server.sh $profile --continue"
    exit 0
fi
for stage in exp1 exp2 exp3 exp4; do
    ocr-mech run --config "$profile" --stage "$stage" || {
        ocr-mech report --config "$profile"
        exit 1
    }
done
ocr-mech report --config "$profile"
