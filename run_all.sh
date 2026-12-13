#!/usr/bin/env bash
# ==============================================================================
# Full Pipeline Execution - One Model, Three Faults
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo "STARTING FULL PIPELINE EXECUTION (NVIDIA RTX 6000 Ada)"
echo "======================================================================"

# Step 0 & 1: Environments check
mkdir -p outputs scripts data logs outputs/interop outputs/checkpoints outputs/tflite

# Step 4: Preprocessing (assumes datasets downloaded)
echo "=== Step 4: Preprocessing ==="
bash 02_run_preprocessing.sh

# Step 5 to 8: Stage 1 Training
echo "=== Steps 5-8: Stage 1 Training ==="
bash 03_run_stage1.sh

# Step 9 & 10: Stage 2 Experiments
echo "=== Steps 9-10: Stage 2 Experiments & Final Table ==="
bash 04_run_stage2.sh

# Step 11: Package deliverables
echo "=== Step 11: Packaging Deliverables ==="
bash package_results.sh

echo "======================================================================"
echo "FULL PIPELINE COMPLETED SUCCESSFULLY!"
echo "Deliverable archive: outputs/all_results.tar.gz"
echo "======================================================================"
