#!/usr/bin/env bash
# ==============================================================================
# Step 11: Verify Deliverables and Create Results Archive
# ==============================================================================
set -euo pipefail

echo "======================================================================"
echo "Step 11: Verifying Final Deliverables"
echo "======================================================================"

DELIVERABLES=(
    "outputs/final_results_table.txt"
    "outputs/experiment1_label_efficiency.png"
    "outputs/experiment1_summary.json"
    "outputs/experiment2_ablation_heatmap.png"
    "outputs/experiment2_summary.json"
    "outputs/experiment3_flash_ram.json"
    "outputs/experiment4_foundation_results.json"
    "outputs/experiment5_bootstrap_ci.json"
    "outputs/model_param_counts.txt"
    "outputs/model_param_counts.env"
    "outputs/finetune_results.json"
    "outputs/stage1_gate.txt"
)

ALL_PRESENT=true
for f in "${DELIVERABLES[@]}"; do
    if [ -f "$f" ]; then
        echo "  [OK] $f"
    else
        echo "  [MISSING] $f"
        ALL_PRESENT=false
    fi
done

if [ "$ALL_PRESENT" = true ]; then
    echo "All deliverables verified!"
else
    echo "Warning: Some deliverables are missing."
fi

tar -czf outputs/all_results.tar.gz outputs/
echo "Packaged -> outputs/all_results.tar.gz"
