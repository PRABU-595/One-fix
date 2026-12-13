#!/usr/bin/env bash
# ==============================================================================
# Complete End-to-End Smoke Test Pipeline (< 10 Minutes)
# 1 seed (42), 3 epochs, label_fraction=[0.10], 200 samples
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo "STARTING COMPLETE PIPELINE SMOKE TEST"
echo "======================================================================"

mkdir -p outputs scripts data logs outputs/interop outputs/checkpoints outputs/tflite

# Direct Python binary detection (prefers venv_main executable directly)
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

echo "[1/6] Model Verification & Parameter Counts..."
$PYTHON scripts/model.py

echo "[2/6] Autoencoder Pretraining (Smoke: 1 seed, 3 epochs)..."
$PYTHON scripts/pretrain.py --smoke

echo "[3/6] Supervised Fine-Tuning (Smoke: 1 seed, frac=0.10)..."
$PYTHON scripts/finetune.py --smoke

echo "[4/6] Checking Stage 1 Gate..."
$PYTHON scripts/stage1_gate.py

echo "[5/6] Running Experiment 1 (Label Efficiency)..."
$PYTHON scripts/experiment1.py

echo "[6/6] Generating Final Results Table..."
$PYTHON scripts/build_final_table.py

echo "======================================================================"
echo "SMOKE TEST COMPLETED SUCCESSFULLY!"
echo "Check outputs/stage1_gate.txt and outputs/final_results_table.txt"
echo "======================================================================"
