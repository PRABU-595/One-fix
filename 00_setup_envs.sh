#!/usr/bin/env bash
# ==============================================================================
# Step 0 & 1: Confirm GPU and Setup the Three Virtual Environments
# Cross-Platform: Works on Ubuntu/Linux (bin/activate) & Windows/Git-Bash (Scripts/activate)
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo "Step 0: Confirming GPU and Creating Project Output Directories"
echo "======================================================================"

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "Warning: nvidia-smi not found in PATH."
fi

mkdir -p outputs scripts data logs outputs/interop outputs/checkpoints outputs/tflite
mkdir -p data/domain_A data/domain_B data/domain_C

# Detect host Python command
PYTHON="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON="python"
fi
echo "Using host Python: $($PYTHON --version 2>&1)"

# Cross-platform activation helper
activate_env() {
    local env_dir="$1"
    if [ -f "${env_dir}/bin/activate" ]; then
        source "${env_dir}/bin/activate"
    elif [ -f "${env_dir}/Scripts/activate" ]; then
        source "${env_dir}/Scripts/activate"
    else
        echo "ERROR: Cannot find activation script in ${env_dir}/bin or ${env_dir}/Scripts"
        exit 1
    fi
}

echo ""
echo "======================================================================"
echo "Step 1: Creating Three Isolated Virtual Environments"
echo "======================================================================"

# 1. venv_main: PyTorch + CUDA (all training, evaluation, experiments 1-2, 5)
echo "[1/3] Setting up venv_main..."
if [ ! -d "venv_main" ]; then
    $PYTHON -m venv venv_main
fi
activate_env "venv_main"
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy scipy scikit-learn pandas matplotlib seaborn tqdm h5py soundfile librosa
deactivate
echo "venv_main ready."

# 2. venv_tflite: INT8 TFLite conversion + inference (experiment 3)
echo "[2/3] Setting up venv_tflite..."
if [ ! -d "venv_tflite" ]; then
    $PYTHON -m venv venv_tflite
fi
activate_env "venv_tflite"
python -m pip install --upgrade pip
python -m pip install ai-edge-torch tensorflow litert-torch onnx onnx2tf numpy scipy
deactivate
echo "venv_tflite ready."

# 3. venv_foundation: Foundation model baselines (experiment 4)
echo "[3/3] Setting up venv_foundation..."
if [ ! -d "venv_foundation" ]; then
    $PYTHON -m venv venv_foundation
fi
activate_env "venv_foundation"
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install momentfm chronos-forecasting granite-tsfm numpy scipy scikit-learn pandas tqdm
deactivate
echo "venv_foundation ready."

echo "All three virtual environments successfully initialized!"
