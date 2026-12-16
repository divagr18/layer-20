#!/usr/bin/env bash
set -euo pipefail

cd ~/decision

echo "=== [B2 1/4] Setup venv + dependencies ==="
bash scripts/aws_setup.sh
source .venv/bin/activate

echo "=== [B2 2/4] CUDA Graph vs Eager Benchmark (Gates 1, 2, 3) ==="
python -u scripts/bench_cuda_graphs.py \
  --model Qwen/Qwen3-4B \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --data-dir data/processed \
  --out-json checkpoints/cuda_graph_timings.json \
  --n-runs 12

echo "=== [B2 3/4] Qwenputer-Style 3-Gate Showcase Demo with CUDA Graphs ==="
mkdir -p assets
python -u scripts/demo.py \
  --model Qwen/Qwen3-4B \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --showcase \
  --cuda-graphs \
  --save-transcript assets/demo_transcript.json

echo "=== [B2 4/4] Full Publication-Grade Rigorous Evaluation (6 Challenges + 3 Tech Checks) ==="
python -u scripts/eval_rigorous.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/processed \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --sweep-dir checkpoints/stage1_sweep \
  --out-json checkpoints/rigorous_eval_box2.json \
  --save-slow-cache checkpoints/slow_preds_cache.json \
  --gen-batch-size 16

echo "=== BOX2_DONE ==="
