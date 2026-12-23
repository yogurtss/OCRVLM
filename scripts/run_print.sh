#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-configs/print_smoke.yaml}"
devices="${CUDA_VISIBLE_DEVICES-0}"
if [[ ! "$devices" =~ ^[^[:space:],]+(,[^[:space:],]+)*$ || "$devices" == "-1" ]]; then
    echo "Set CUDA_VISIBLE_DEVICES to one or more visible GPU IDs." >&2
    exit 2
fi
IFS=, read -r -a gpus <<< "$devices"
study=(ocr-mech print-study --config "$profile")
if (( ${#gpus[@]} == 1 )); then
    CUDA_VISIBLE_DEVICES="$devices" exec "${study[@]}" --mode run
fi

"${study[@]}" --mode prepare
pids=()
for index in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="${gpus[index]}" "${study[@]}" --mode run \
        --num-shards "${#gpus[@]}" --shard-index "$index" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "A worker failed. Check workers/ and rerun the same profile to resume." >&2
    exit 1
fi
"${study[@]}" --mode report
