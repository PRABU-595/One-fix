#!/usr/bin/env bash
# ==============================================================================
# Step 9 & 10: Stage 2 Experiments (H1 to H5) and Final Results Table
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo "Stage 2: Confirming Stage 1 Gate..."
echo "======================================================================"

if python -c "import numpy" &> /dev/null; then
    PYTHON="python"
elif python3 -c "import numpy" &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    PYTHON="python3"
fi

$PYTHON -c "
import sys, os
gate_path = 'outputs/stage1_gate.txt'
if not os.path.exists(gate_path):
    print('ERROR: outputs/stage1_gate.txt not found. Stage 1 must complete first.'); sys.exit(1)
with open(gate_path, 'r') as f:
    content = f.read()
if 'PASS' not in content:
    print('ERROR: Gate file does not indicate PASS. Aborting Stage 2.'); sys.exit(1)
print('Gate confirmed. Proceeding to Stage 2 Experiments.')
"

activate_env() {
    local env_dir="$1"
    if [ -f "${env_dir}/bin/activate" ]; then
        source "${env_dir}/bin/activate"
    elif [ -f "${env_dir}/Scripts/activate" ]; then
        source "${env_dir}/Scripts/activate"
    elif [ -d "${env_dir}/conda-meta" ]; then
        conda activate "./${env_dir}" 2>/dev/null || true
    fi
}

echo ""
echo "======================================================================"
echo "Stage 2 - Experiments 1, 2, 5 (venv_main)"
echo "======================================================================"
activate_env "venv_main"
echo "Running Experiment 1: Label Efficiency (H1 + H2)..."
$PYTHON scripts/experiment1.py

echo "Running Experiment 2: Ablation of Pretrain Configurations..."
$PYTHON scripts/experiment2.py

echo "Running Experiment 5: Bootstrap 95% Confidence Intervals..."
$PYTHON scripts/experiment5.py
if type deactivate &> /dev/null; then deactivate 2>/dev/null || true; fi

echo ""
echo "======================================================================"
echo "Stage 2 - Experiment 3: INT8 TFLite Flash & RAM (venv_tflite)"
echo "======================================================================"
activate_env "venv_tflite"
$PYTHON scripts/experiment3.py
if type deactivate &> /dev/null; then deactivate 2>/dev/null || true; fi

echo ""
echo "======================================================================"
echo "Stage 2 - Experiment 4: Foundation Model Baselines (venv_foundation)"
echo "======================================================================"
activate_env "venv_foundation"
$PYTHON scripts/experiment4.py
if type deactivate &> /dev/null; then deactivate 2>/dev/null || true; fi

echo ""
echo "======================================================================"
echo "Step 10: Aggregating Deliverables and Generating Final Results Table"
echo "======================================================================"
activate_env "venv_main"
$PYTHON scripts/build_final_table.py
if type deactivate &> /dev/null; then deactivate 2>/dev/null || true; fi

echo "Stage 2 complete! Final table saved to outputs/final_results_table.txt"
