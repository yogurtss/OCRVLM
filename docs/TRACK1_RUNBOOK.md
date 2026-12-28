# Track 1: Mechanistic-Guided Hard-Density Counterfactual Calibration

This runbook documents the Track 1 pipeline (`scripts/track1_train_eval.py`) for large-scale GPU server runs across architectures (**PaddleOCR-VL-1.8**, **OvisOCR3**, **OXR-1.0**) and full held-out benchmarks (`full_paddle_eval.jsonl`, 2,517 blocks + `server_vis.jsonl`, 180 lines).

## 1. Verified Local Pilot Summary (RTX 5070 Ti 16 GB, PaddleOCR-VL-1.8)

All arms below run at **strictly 1.00× native greedy inference speed** (`merge_and_unload()`), with **zero target-word overlap** against CHAOS-Bench and **strict document-group isolation** against OmniDocBench / Real5-OmniDocBench / VisCGEC:

| Held-Out Metric (Pilot Split) | Frozen Baseline | `hard_targeted` (L12–L16, 0.077% params) | `hard_full` (L0–L17, 0.276% params) |
| :--- | :---: | :---: | :---: |
| **CHAOS-Bench Target Recall (↑)** | 26.50% (31/117) | **37.61%** (+11.11%) | **51.28%** (**+24.78%**) |
| **VisCGEC `server_vis` Faithful Recall (↑)** | 86.76% (CER 1.996%) | **91.18%** (CER **1.621%**) | **89.71%** (CER 1.740%) |
| **OmniDoc Clear (Text↓ / Formula↓ / Table TEDS↑)** | 3.86 / 13.27 / 97.71 | 3.91 / 13.27 / **97.92** | 3.96 / **13.09** / **97.90** |
| **Real5 Degraded (Text↓ / Formula↓ / Table TEDS↑)** | 6.81 / 15.45 / 94.71 | **6.10** / **15.18** / **94.92** | **6.51** / **12.96** / **95.80** |
| **Repeated-Spelling 15-Page `OX_Ohist` (↑)** | 3/15 (`hist_gap` 6.45) | **5/15** (`hist_gap` **4.50**) | **7/15** (`hist_gap` 5.35) |

Key mechanistic context from Step 1 & Step 1b (3 independent architectures: Ernie / Qwen3.5-Hybrid / Qwen3):
- Visual-Copy Heads and History-Copy Overwrite Heads are disjoint (**0/8 overlap** on PaddleOCR-VL-1.8 and OXR-1.0) and depth-separated (Visual mid-depth `0.59–0.74` → History late-depth `0.77–0.89`).
- `hard_targeted` (mid-late layers only) selectively suppresses History-Copy overwrite (`hist_gap -30.2%`), while `hard_full` additionally recalibrates early/mid visual-to-BPE spelling binding (`+24.78%` on CHAOS, plus gains across all 3 Real5 tasks).

---

## 2. Server Environment Setup

```bash
# 1. Install package + peft
pip install -e '.[dev]'
pip install peft

# 2. Ensure at least one Latin TrueType font (+ optional CJK font) is installed
# Debian/Ubuntu:
#   sudo apt-get install -y fonts-dejavu-core fonts-noto-cjk
# Or pass --font-dir /path/to/fonts

# 3. Point to your benchmark root and model snapshots
export OCR_BENCH_ROOT=/path/to/data/benchmarks
export OCR_MODEL_PADDLE18=/path/to/paddleocr-vl-18
export OCR_MODEL_OVISOCR3=/path/to/OvisOCR3
export OCR_MODEL_OXR1=/path/to/OXR-1.0
```

Expected files under `$OCR_BENCH_ROOT`:
- `full_suite/full_paddle_eval.jsonl` (2,517 held-out blocks)
- `full_suite/full_train_pool.jsonl` (711 disjoint real anchor items)
- `public_mini/server_vis.jsonl` (180 VisCGEC lines, optional)

---

## 3. Running Large-Scale Experiments

### A. Quick Pilot Verification (~15 min on 1 GPU)
```bash
python scripts/track1_train_eval.py \
  --arch paddle \
  --model-path "$OCR_MODEL_PADDLE18" \
  --eval-mode pilot \
  --arms baseline,hard_targeted,hard_full \
  --output runs/track1_paddle18_pilot
```

### B. Full 2,517-Block Benchmark + Full Ablation Matrix (Multi-GPU Parallel)
Every arm writes resumable per-sample JSONL predictions under `<output>/<arm>/eval_full/*.jsonl`, so interrupted runs resume automatically.

Launch each arm on its own GPU in parallel:
```bash
OUT=runs/track1_paddle18_full

CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms baseline      --output "$OUT" &
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms hard_targeted --output "$OUT" &
CUDA_VISIBLE_DEVICES=2 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms hard_full     --output "$OUT" &
CUDA_VISIBLE_DEVICES=3 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms hard_early    --output "$OUT" &
CUDA_VISIBLE_DEVICES=4 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms hard_random   --output "$OUT" &
CUDA_VISIBLE_DEVICES=5 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms hard_no_kl    --output "$OUT" &
CUDA_VISIBLE_DEVICES=6 python scripts/track1_train_eval.py --arch paddle --model-path "$OCR_MODEL_PADDLE18" --eval-mode full --arms easy_full     --output "$OUT" &
wait
```

### C. Cross-Architecture Replication (OvisOCR3 & OXR-1.0)
Targeted layers are resolved dynamically per architecture (`[15,19,23]` for OvisOCR3 full-attention layers; `[19..26]` for 28-layer OXR-1.0):

```bash
# OvisOCR3 (Qwen3.5 Hybrid)
CUDA_VISIBLE_DEVICES=0 python scripts/track1_train_eval.py \
  --arch ovis \
  --model-path "$OCR_MODEL_OVISOCR3" \
  --eval-mode full \
  --arms baseline,hard_targeted,hard_full \
  --output runs/track1_ovis_full

# OXR-1.0 (Qwen3)
CUDA_VISIBLE_DEVICES=1 python scripts/track1_train_eval.py \
  --arch oxr \
  --model-path "$OCR_MODEL_OXR1" \
  --eval-mode full \
  --arms baseline,hard_targeted,hard_full \
  --output runs/track1_oxr_full
```

### D. Train Once, Evaluate Sharded Across Multiple GPUs
```bash
# Step 1: Train adapters only (~3-4 min per arm)
python scripts/track1_train_eval.py \
  --arch paddle --model-path "$OCR_MODEL_PADDLE18" \
  --arms hard_targeted,hard_full --skip-eval \
  --output runs/track1_paddle18_full

# Step 2: Evaluate a saved adapter across 4 GPUs in parallel
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/track1_train_eval.py \
    --arch paddle --model-path "$OCR_MODEL_PADDLE18" \
    --adapter-path runs/track1_paddle18_full/hard_full/adapter \
    --eval-mode full --eval-shard "${i}/4" \
    --output runs/track1_paddle18_full &
done
wait
```

### E. Scaling Counterfactual Training Data
To test data-scaling curves on the server, adjust `--n-en-pairs` (up to all non-forbidden entries in `EN_WORD_BANK`, ~145 pairs × 4 = 580 dense blocks), `--n-real-anchor`, `--lora-r`, `--epochs`, and `--seed`:
```bash
python scripts/track1_train_eval.py \
  --arch paddle --model-path "$OCR_MODEL_PADDLE18" \
  --arms hard_targeted,hard_full \
  --n-en-pairs 140 --n-real-anchor 240 --epochs 3 --lr 2e-4 --lora-r 16 \
  --eval-mode full --output runs/track1_paddle18_scaled
```
