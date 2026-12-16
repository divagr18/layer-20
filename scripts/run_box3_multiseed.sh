#!/usr/bin/env bash
set -euo pipefail

cd ~/decision

echo "=== [B3 1/4] Setup venv + dependencies ==="
bash scripts/aws_setup.sh
source .venv/bin/activate

echo "=== [B3 2/4] Pretokenize splits ==="
python -u scripts/pretokenize_dataset.py \
  --model Qwen/Qwen3-4B \
  --in-dir data/processed \
  --out-dir data/pretokenized

echo "=== [B3 3/4] Multi-Seed k=20 Training (seed=123, 6 epochs) ==="
python -u scripts/train_layer_sweep.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/pretokenized \
  --out-dir checkpoints/seed123 \
  --k-grid 20 \
  --epochs 6 \
  --batch-size 4 \
  --grad-accum 16 \
  --seed 123

echo "=== [B3 4/4] Multi-Seed k=20 Training (seed=777, 6 epochs) ==="
python -u scripts/train_layer_sweep.py \
  --model Qwen/Qwen3-4B \
  --data-dir data/pretokenized \
  --out-dir checkpoints/seed777 \
  --k-grid 20 \
  --epochs 6 \
  --batch-size 4 \
  --grad-accum 16 \
  --seed 777

echo "=== BOX3_DONE ==="
