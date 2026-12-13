#!/usr/bin/env bash
# ==============================================================================
# Step 2: Download & Prepare Datasets (Domains A, B, C)
# ==============================================================================
set -euo pipefail

GEN_SAMPLE=false
for arg in "$@"; do
    if [ "$arg" == "--sample" ] || [ "$arg" == "--smoke" ]; then
        GEN_SAMPLE=true
    fi
done

echo "======================================================================"
echo "Step 2: Preparing Dataset Repositories & Directories"
echo "======================================================================"

mkdir -p data/domain_A data/domain_B/normal data/domain_B/leak data/domain_C

PYTHON="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON="python"
fi

# 1. Domain C: SKAB Telemetry (Direct archive download with git fallback)
echo ""
echo "[1/3] Downloading Domain C - SKAB Telemetry..."
rm -rf data/domain_C/SKAB.tmp 2>/dev/null || true

if [ ! -d "data/domain_C/SKAB/data" ]; then
    echo "Running resilient Python archive downloader for SKAB..."
    $PYTHON scripts/download_skab.py || {
        echo "Python download failed, falling back to git clone --depth 1..."
        rm -rf data/domain_C/SKAB
        git clone --depth 1 https://github.com/waico/SKAB.git data/domain_C/SKAB
    }
else
    echo "SKAB repository already installed."
fi

# 2. Domain B: Water Pipe Acoustics
echo ""
echo "[2/3] Domain B - Mendeley Water Pipe Acoustics:"
echo "  URL: https://data.mendeley.com/datasets/p6kk6ryk7d"
echo "  Directions:"
echo "    - Open the URL in browser and click 'Download All'"
echo "    - Extract normal .wav files into: data/domain_B/normal/"
echo "    - Extract leak .wav files into:   data/domain_B/leak/"

# 3. Domain A: Z24 Bridge Vibration
echo ""
echo "[3/3] Domain A - Z24 Bridge Vibration:"
echo "  URL: https://zenodo.org/record/3745914"
echo "  Directions:"
echo "    - Open the URL in browser and download the KW43 subset (.mat files, ~4.1 GB)"
echo "    - Place the .mat files into:      data/domain_A/ (e.g. Z24_KW43_*.mat)"

if [ "$GEN_SAMPLE" = true ]; then
    echo ""
    echo "Generating minimal sample test data (--sample)..."
    $PYTHON scripts/generate_dummy_data.py
fi

echo ""
echo "======================================================================"
echo "Verification:"
echo "======================================================================"

$PYTHON -c "
import glob
files = sorted(glob.glob('data/domain_A/Z24_KW43*.mat') + glob.glob('data/domain_A/**/Z24_KW43*.mat', recursive=True))
print(f'  Domain A: {len(files)} KW43 .mat files found.')
" || true

$PYTHON -c "
import glob
norm = glob.glob('data/domain_B/normal/**/*.wav', recursive=True) + glob.glob('data/domain_B/normal/*.wav')
leak = glob.glob('data/domain_B/leak/**/*.wav', recursive=True) + glob.glob('data/domain_B/leak/*.wav')
print(f'  Domain B: {len(norm)} normal, {len(leak)} leak .wav files found.')
" || true

$PYTHON -c "
import glob
csvs = glob.glob('data/domain_C/SKAB/**/*.csv', recursive=True)
print(f'  Domain C: {len(csvs)} SKAB CSV files found.')
" || true

echo "======================================================================"
