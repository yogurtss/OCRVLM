#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-smoke}"
if [[ "$profile" != *.yaml ]]; then
    profile="configs/documents/$profile.yaml"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
function run_document_stage() {
    ocr-mech documents --config "$profile" --mode "$1"
}
case "${2:-baseline}" in
    baseline)
        run_document_stage prepare
        run_document_stage behavior
        echo "Review summary.md, spans.csv and transcriptions.parquet before interventions."
        ;;
    --continue)
        run_document_stage trace
        run_document_stage patch
        ;;
    plan|prepare|behavior|trace|probe|patch|replay|report) run_document_stage "$2" ;;
    *) echo "Expected baseline, --continue or a documents mode" >&2; exit 2 ;;
esac
