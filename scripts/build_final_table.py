"""
Aggregate all experiment outputs into a single final results table.
"""
import json
import os
import sys
import numpy as np


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: could not parse {path}: {e}")
        return None


def main():
    exp1 = load_json('outputs/experiment1_summary.json') or []
    exp2 = load_json('outputs/experiment2_summary.json') or {}
    exp3 = load_json('outputs/experiment3_flash_ram.json') or {}
    exp4 = load_json('outputs/experiment4_foundation_results.json') or {}
    exp5 = load_json('outputs/experiment5_bootstrap_ci.json') or {}

    lines = ["=" * 78, "FINAL RESULTS SUMMARY - ONE MODEL, THREE FAULTS", "=" * 78, ""]

    ft_results = load_json('outputs/finetune_results.json') or []

    # H1 + H2: Label efficiency across key regimes (10% Low-Label & 100% Full-Label)
    configs_to_report = ['pretrain_all', 'pretrain_BC', 'pretrain_AC', 'pretrain_AB', 'pretrain_A', 'pretrain_B', 'pretrain_C']
    evaluated_fracs = sorted(list(set(r.get('label_frac', 1.0) for r in ft_results))) if ft_results else [1.00]
    report_fracs = [f for f in [0.10, 1.00] if any(abs(ef - f) < 0.005 for ef in evaluated_fracs)]
    if not report_fracs and evaluated_fracs:
        report_fracs = [evaluated_fracs[-1]]

    for target_frac in report_fracs:
        regime_label = "Low-Label Regime (10% Labels)" if abs(target_frac - 0.10) < 0.005 else f"Label Fraction = {target_frac:.2f}"
        lines.append(f"H1/H2 - {regime_label} (mean AUROC +/- std across seeds)")
        lines.append(f"{'Config':<20} {'Domain A':>18} {'Domain B':>18} {'Domain C':>18}")
        lines.append("-" * 76)

        for config in configs_to_report:
            row = [f"{config:<20}"]
            has_any = False
            for domain in ['A', 'B', 'C']:
                vals = [
                    r['auroc'] for r in ft_results
                    if r['pretrain'] == config and r['domain'] == domain
                    and abs(r['label_frac'] - target_frac) < 0.005
                    and r.get('auroc') is not None and not np.isnan(r['auroc'])
                ]
                if vals:
                    has_any = True
                    m = float(np.mean(vals))
                    s = float(np.std(vals))
                    row.append(f"{m:>10.4f} ±{s:.3f}")
                else:
                    row.append(f"{'N/A':>18}")
            if has_any:
                lines.append(''.join(row))
        lines.append("")

    # H3: Flash savings
    if exp3.get('flash'):
        fl = exp3['flash']
        lines.append("H3 - Flash Storage Savings & Microcontroller Memory Footprint")
        lines.append(f"  Shared Model (deduplicated): {fl.get('shared_dedup_total_kb', 0.0):.1f} KB")
        lines.append(f"  Separate Models (sum):       {fl.get('separate_total_kb', 0.0):.1f} KB")
        pct = fl.get('flash_saving_pct')
        kb_saved = fl.get('flash_saving_kb')
        if pct is not None:
            lines.append(f"  Flash Memory Saved:          {pct:.1f}% ({kb_saved:.1f} KB)")
        lines.append("")

    # RAM Fit Analysis
    if exp3.get('ram'):
        rm = exp3['ram']
        lines.append("Microcontroller RAM Fit Analysis (tensors + preprocessing buffers):")
        for key, info in rm.items():
            tot = info.get('total_kb', 0.0)
            fits_info = info.get('fits_tensors_only', {})
            fits_str = ", ".join([f"{mcu}: {'YES' if fits else 'NO'}" for mcu, fits in fits_info.items()])
            lines.append(f"  Domain {key:<12}: Total RAM = {tot:>6.1f} KB  [{fits_str}]")
        lines.append("")

    # H4: Foundation model comparison
    if exp4:
        lines.append("H4 - Foundation Model Zero-Shot AUROC Comparison")
        for k, v in exp4.items():
            lines.append(f"  {k:<35}: {v:.4f}")
        lines.append("")

    # H5: Bootstrap CI
    if exp5:
        lines.append("H5 - Bootstrap 95% Confidence Intervals (by recording / file unit)")
        for k, v in exp5.items():
            lo = v.get('ci_lo')
            hi = v.get('ci_hi')
            score = v.get('auroc')
            s_str = f"{score:.4f}" if (score is not None and not np.isnan(score)) else "N/A"
            lo_str = f"{lo:.4f}" if (lo is not None and not np.isnan(lo)) else "N/A"
            hi_str = f"{hi:.4f}" if (hi is not None and not np.isnan(hi)) else "N/A"
            lines.append(f"  {k:<32}: {s_str} [95% CI: {lo_str}, {hi_str}]")
        lines.append("")

    lines.append("=" * 78)

    table = '\n'.join(lines)
    print(table)

    os.makedirs('outputs', exist_ok=True)
    with open('outputs/final_results_table.txt', 'w', encoding='utf-8') as f:
        f.write(table)
    print("\nSaved -> outputs/final_results_table.txt")


if __name__ == '__main__':
    main()
