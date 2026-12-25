#!/usr/bin/env bash
# Multi-GPU launcher for YAML-configured HNCD evaluation (configs/hncd_mini.yaml or configs/hncd_full.yaml).
# Example:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_hncd_server.sh configs/hncd_full.yaml
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_hncd_server.sh configs/hncd_mini.yaml --models paddleocr_vl18

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config.yaml> [extra args for run_hncd_config.py]" >&2
  exit 1
fi

CONFIG="$1"
shift
EXTRA_ARGS=("$@")
PYTHON="${PYTHON:-python}"

# Build manifest once up-front if missing
MANIFEST=$("$PYTHON" -c "import yaml, pathlib; cfg=yaml.safe_load(open('$CONFIG')); print(pathlib.Path(cfg['manifest']))")
if [[ ! -f "$MANIFEST" ]]; then
  echo "[hncd_server] Manifest $MANIFEST missing; building from config..."
  "$PYTHON" scripts/build_full_benchmark.py --config "$CONFIG"
fi

GPU_LIST="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -r -a GPUS <<< "$GPU_LIST"
NUM_SHARDS="${#GPUS[@]}"

echo "[hncd_server] Config=$CONFIG | GPUs=${GPU_LIST} (shards=${NUM_SHARDS})"

if [[ "$NUM_SHARDS" -le 1 ]]; then
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" scripts/run_hncd_config.py \
    --config "$CONFIG" --device cuda:0 --num-shards 1 --shard-index 0 "${EXTRA_ARGS[@]}"
  exit 0
fi

PIDS=()
for idx in "${!GPUS[@]}"; do
  gpu="${GPUS[$idx]}"
  echo "[hncd_server] Launching shard ${idx}/${NUM_SHARDS} on GPU ${gpu}..."
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/run_hncd_config.py \
    --config "$CONFIG" --device cuda:0 --num-shards "$NUM_SHARDS" --shard-index "$idx" "${EXTRA_ARGS[@]}" &
  PIDS+=("$!")
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILED=1
  fi
done

if [[ "$FAILED" -ne 0 ]]; then
  echo "[hncd_server] ERROR: One or more shards failed; skipping merge." >&2
  exit 1
fi

echo "[hncd_server] All shards finished; merging predictions and computing 4-quadrant + TEDS/TEDS-S scorecards..."
"$PYTHON" scripts/run_hncd_config.py \
  --config "$CONFIG" --num-shards "$NUM_SHARDS" --merge-only "${EXTRA_ARGS[@]}"
