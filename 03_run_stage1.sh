#!/usr/bin/env bash
# ==============================================================================
# Step 5 to 8: Stage 1 Pipeline (Model Verification, Pretrain, Finetune, Gate)
# Supports: --smoke, --norm batch
# ==============================================================================
set -euo pipefail

SMOKE_FLAG=""
NORM_FLAG="group"

while [ $# -gt 0 ]; do
    case "$1" in
        --smoke)
            SMOKE_FLAG="--smoke"
            shift
            ;;
        --norm)
            NORM_FLAG="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

echo "======================================================================"
echo "Stage 1: Training & Gate Verification (norm=$NORM_FLAG $SMOKE_FLAG)"
echo "======================================================================"

if [ -f "./venv_main/python.exe" ]; then
    PYTHON="./venv_main/python.exe"
elif [ -f "./venv_main/Scripts/python.exe" ]; then
    PYTHON="./venv_main/Scripts/python.exe"
elif [ -f "./venv_main/bin/python" ]; then
    PYTHON="./venv_main/bin/python"
elif [ -f "./venv_main/bin/python3" ]; then
    PYTHON="./venv_main/bin/python3"
elif python -c "import torch" &> /dev/null; then
    PYTHON="python"
elif python3 -c "import torch" &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    PYTHON="python3"
fi

echo "Using Python: $($PYTHON --version 2>&1) [$PYTHON]"

echo "[1/4] Running Model Verification & Parameter Counting..."
$PYTHON scripts/model.py

echo "[2/4] Running Phase 1 Autoencoder Pretraining..."
$PYTHON scripts/pretrain.py $SMOKE_FLAG --norm "$NORM_FLAG"

echo "[3/4] Running Phase 2 Supervised Head Fine-Tuning..."
$PYTHON scripts/finetune.py $SMOKE_FLAG --norm "$NORM_FLAG"

echo "[4/4] Evaluating Stage 1 Gate..."
$PYTHON scripts/stage1_gate.py --norm "$NORM_FLAG"

echo "Stage 1 finished successfully! Gate PASS confirmed."
