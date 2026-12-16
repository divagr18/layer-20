#!/usr/bin/env bash
# End-to-End AWS Stage 1 -> Stage 4 Runner (Spot-Resilient with Optional S3 Sync)
#
# Usage:
#   source .venv/bin/activate
#   MODEL=Qwen/Qwen3-4B S3_BUCKET=s3://my-bucket/decision bash scripts/run_aws_pipeline.sh
#
# Optional env overrides:
#   MODEL=Qwen/Qwen3-4B          (or Qwen/Qwen3-8B)
#   SPLIT_K=auto                 (or explicit integer e.g. 16)
#   S1_EPOCHS=6 S2_EPOCHS=3 S3_EPOCHS=15
#   S3_BUCKET=""                 (if set, syncs checkpoints/ to S3 after every stage)

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-4B}"
SPLIT_K="${SPLIT_K:-auto}"
S1_EPOCHS="${S1_EPOCHS:-6}"
S1_BS="${S1_BS:-8}"
S1_GA="${S1_GA:-8}"
S2_EPOCHS="${S2_EPOCHS:-3}"
S2_BS="${S2_BS:-2}"
S2_GA="${S2_GA:-16}"
S3_EPOCHS="${S3_EPOCHS:-15}"
S3_MAX_CAL="${S3_MAX_CAL:-2000}"
S3_GEN_BS="${S3_GEN_BS:-16}"
S3_BUCKET="${S3_BUCKET:-}"
EVAL_LIMIT="${EVAL_LIMIT:-500}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1

mkdir -p logs checkpoints
LOG_FILE="logs/pipeline_$(date +%Y%m%d_%H%M%S).log"

sync_s3() {
  if [ -n "$S3_BUCKET" ] && command -v aws >/dev/null 2>&1; then
    echo ">>> Syncing checkpoints/ to $S3_BUCKET/checkpoints/ ..."
    aws s3 sync checkpoints/ "${S3_BUCKET%/}/checkpoints/" --only-show-errors
  fi
}

{
  echo "============================================================"
  echo "Style 2 Depth-Split Fusion Pipeline | MODEL=$MODEL"
  echo "Log: $LOG_FILE"
  echo "============================================================"

  # 0. Pre-tokenize once offline (eliminates 4-vCPU BPE bottleneck)
  if [ ! -f "data/pretokenized/train_s1_s2.pt" ]; then
    echo ">>> [Step 0] Pre-tokenizing data/processed/ ..."
    python -u scripts/pretokenize_dataset.py --model "$MODEL"
  else
    echo ">>> [Step 0] Reusing existing data/pretokenized/."
  fi

  # 1. Stage 1: Simultaneous 4-layer sweep (k in {8, 12, 16, 20}) + cal_voc calibration
  if [ ! -f "checkpoints/stage1_sweep/sweep_summary.json" ]; then
    echo ">>> [Stage 1] Running 4-layer parallel sweep (k=8,12,16,20)..."
    python -u scripts/train_layer_sweep.py \
      --model "$MODEL" \
      --k-grid 8 12 16 20 \
      --batch-size "$S1_BS" \
      --grad-accum "$S1_GA" \
      --epochs "$S1_EPOCHS"
    sync_s3
  else
    echo ">>> [Stage 1] Reusing existing checkpoints/stage1_sweep/sweep_summary.json."
  fi

  # Auto-select optimal k* (maximize decision_acc + 0.5*error_detect_auroc + 0.5*mode_auroc - 0.005*k)
  if [ "$SPLIT_K" = "auto" ]; then
    SPLIT_K=$(python -c "
import json
s = json.load(open('checkpoints/stage1_sweep/sweep_summary.json'))['val_id']
best_k = max(
    s.keys(),
    key=lambda k: s[k]['decision_acc'] + 0.5*s[k]['error_detect_auroc'] + 0.5*s[k]['mode_auroc'] - 0.005*int(k)
)
print(best_k)
")
  fi
  echo ">>> Selected optimal split layer: k* = $SPLIT_K"

  # 2. Stage 2: Upper-Layer-Only LoRA SFT (layers k*..35)
  if [ ! -f "checkpoints/stage2_upper_lora.pt" ]; then
    echo ">>> [Stage 2] Training Upper-Only ScaledLoraLinear SFT (layers $SPLIT_K..L-1)..."
    python -u scripts/train_upper_lora.py \
      --model "$MODEL" \
      --split-k "$SPLIT_K" \
      --batch-size "$S2_BS" \
      --grad-accum "$S2_GA" \
      --epochs "$S2_EPOCHS"
    sync_s3
  else
    echo ">>> [Stage 2] Reusing existing checkpoints/stage2_upper_lora.pt."
  fi

  # 3. Stage 3: On-Policy Local VoC Calibration on held-out cal_voc (6,000 items)
  if [ ! -f "checkpoints/stage3_calibrated_exit.pt" ]; then
    echo ">>> [Stage 3] Calibrating VoC head on held-out cal_voc..."
    python -u scripts/calibrate_voc.py \
      --model "$MODEL" \
      --exit-ckpt "checkpoints/stage1_sweep/exit_k${SPLIT_K}.pt" \
      --lora-ckpt "checkpoints/stage2_upper_lora.pt" \
      --max-cal-items "$S3_MAX_CAL" \
      --gen-batch-size "$S3_GEN_BS" \
      --epochs "$S3_EPOCHS"
    sync_s3
  else
    echo ">>> [Stage 3] Reusing existing checkpoints/stage3_calibrated_exit.pt."
  fi

  # 4. Stage 4: Self-Supervised OOD Flywheel Experiment
  echo ">>> [Stage 4] Running self-supervised OOD flywheel proof..."
  python -u scripts/run_flywheel_exp.py \
    --model "$MODEL" \
    --exit-ckpt "checkpoints/stage3_calibrated_exit.pt" \
    --lora-ckpt "checkpoints/stage2_upper_lora.pt"
  sync_s3

  # 5. Phase 4: Pareto, OOD Elasticity, Mode Gate AUROC & Per-M ECE Evaluation
  echo ">>> [Phase 4] Running full Pareto & calibration evaluation..."
  python -u scripts/eval_baselines.py \
    --model "$MODEL" \
    --exit-ckpt "checkpoints/stage3_calibrated_exit.pt" \
    --lora-ckpt "checkpoints/stage2_upper_lora.pt" \
    --limit "$EVAL_LIMIT"
  sync_s3

  echo "============================================================"
  echo "ALL STAGES COMPLETE! Reports saved under checkpoints/:"
  ls -lh checkpoints/
  echo "============================================================"
} 2>&1 | tee "$LOG_FILE"
