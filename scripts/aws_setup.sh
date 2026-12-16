#!/usr/bin/env bash
# One-shot AWS g6e.xlarge (1x NVIDIA L40S 48 GB) environment bootstrap.
# Usage: bash scripts/aws_setup.sh

set -euo pipefail

echo "=== 1. Hardware & Disk Sanity Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h .

echo "=== 2. Python Virtualenv Setup ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip

echo "=== 3. Installing Requirements ==="
pip install -r requirements.txt

echo "=== 4. Verifying CUDA BF16 Support ==="
python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available!'
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print('BF16 supported:', torch.cuda.is_bf16_supported())
"

echo "=== 5. Running All 23 Correctness Invariant Tests ==="
pytest -v tests/

echo ""
echo "Setup complete! Activate with: source .venv/bin/activate"
echo "Then launch training with:     bash scripts/run_aws_pipeline.sh"
