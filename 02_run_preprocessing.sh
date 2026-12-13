#!/usr/bin/env bash
# ==============================================================================
# Step 4: Run Preprocessing for Domains A, B, and C
# ==============================================================================
set -euo pipefail

# Detect working Python interpreter (prioritizes whichever has numpy installed)
if python -c "import numpy" &> /dev/null; then
    PYTHON="python"
elif python3 -c "import numpy" &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    PYTHON="python3"
fi

echo "======================================================================"
echo "Step 4: Executing Domain Preprocessing Pipeline"
echo "Using Python: $($PYTHON --version 2>&1) [$PYTHON]"
echo "======================================================================"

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

activate_env "venv_main"

echo "[1/3] Running Domain A Preprocessing (Z24 Bridge STFT)..."
$PYTHON scripts/preprocess_A.py

echo "[2/3] Running Domain B Preprocessing (Pipe Acoustic STFT)..."
$PYTHON scripts/preprocess_B.py

echo "[3/3] Running Domain C Preprocessing (SKAB Telemetry)..."
$PYTHON scripts/preprocess_C.py

if type deactivate &> /dev/null; then deactivate 2>/dev/null || true; fi
echo "Preprocessing successfully completed for all three domains!"
