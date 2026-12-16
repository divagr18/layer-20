#!/usr/bin/env bash
set -euo pipefail

cd ~/decision

echo "=== [1/6] Setup venv + dependencies ==="
bash scripts/aws_setup.sh
source .venv/bin/activate

echo "=== [2/6] Pretokenize splits (cached) ==="
python -u scripts/pretokenize_dataset.py \
  --model Qwen/Qwen3-4B \
  --in-dir data/processed \
  --out-dir data/pretokenized

echo "=== [3/6] Train Multi-Depth (k=28, k=36) & Latent Deliberation (k=20, R=1/2/4) ==="
python -u scripts/train_depth_and_latent.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/pretokenized \
  --init-k20 checkpoints/stage1_sweep/exit_k20.pt \
  --out-dir checkpoints/extensions \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 8

echo "=== [4/6] Publication-Grade Rigorous Evaluation (All 6 Challenges + 3 Tech Checks + Cascade) ==="
python -u scripts/eval_rigorous.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/processed \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --ext-dir checkpoints/extensions \
  --sweep-dir checkpoints/stage1_sweep \
  --out-json checkpoints/rigorous_eval_report.json \
  --gen-batch-size 32

echo "=== [5/6] CUDA Graph vs Eager Benchmark (Gates 1, 2, 3) ==="
python -u scripts/bench_cuda_graphs.py \
  --model Qwen/Qwen3-4B \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --data-dir data/processed \
  --out-json checkpoints/cuda_graph_timings.json \
  --n-runs 12

echo "=== [6/6] Run Qwenputer-Style 3-Gate Showcase Demo with CUDA Graphs ==="
mkdir -p assets
python -u scripts/demo.py \
  --model Qwen/Qwen3-4B \
  --exit-ckpt checkpoints/stage3_calibrated_exit.pt \
  --lora-ckpt checkpoints/stage2_upper_lora.pt \
  --showcase \
  --cuda-graphs \
  --save-transcript assets/demo_transcript.json

echo "=== ALL_RIGOROUS_AWS_STAGES_DONE ==="
