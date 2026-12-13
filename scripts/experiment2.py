"""
H1 ablation: Which combination of domains to pretrain on matters?
Compares: pretrain_all, pretrain_BC, pretrain_AC, pretrain_AB, pretrain_A, pretrain_B, pretrain_C.
At full label fraction (1.00) per domain, or highest available fraction in smoke test.
"""
import json
import os
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

CONFIGS = ['pretrain_all', 'pretrain_BC', 'pretrain_AC', 'pretrain_AB',
           'pretrain_A', 'pretrain_B', 'pretrain_C']
DOMAINS = ['A', 'B', 'C']


def main():
    path = 'outputs/finetune_results.json'
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run Stage 1 fine-tuning first.")

    with open(path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    # Determine available label fractions
    all_fracs = sorted(list(set(r['label_frac'] for r in results)))
    target_frac = max(all_fracs) if all_fracs else 1.00
    print(f"Experiment 2 evaluating at label_fraction={target_frac:.2f}")

    target_results = [r for r in results if abs(r['label_frac'] - target_frac) < 0.005]

    summary = {}
    for config in CONFIGS:
        summary[config] = {}
        for domain in DOMAINS:
            relevant = [
                r['auroc'] for r in target_results
                if r['pretrain'] == config and r['domain'] == domain
                and r.get('auroc') is not None and not np.isnan(r['auroc'])
            ]
            summary[config][domain] = {
                'mean': float(np.nanmean(relevant)) if relevant else None,
                'std': float(np.nanstd(relevant)) if relevant else None,
                'n': len(relevant),
            }

    if HAS_MATPLOTLIB:
        # Plot heatmap of mean AUROC
        fig, ax = plt.subplots(figsize=(10, 6))
        data = np.zeros((len(CONFIGS), len(DOMAINS)), dtype=np.float32)
        for i, config in enumerate(CONFIGS):
            for j, domain in enumerate(DOMAINS):
                val = summary[config][domain]['mean']
                data[i, j] = val if val is not None else 0.5

        im = ax.imshow(data, vmin=0.5, vmax=1.0, cmap='RdYlGn', aspect='auto')
        ax.set_xticks(range(len(DOMAINS)))
        ax.set_xticklabels([f"Domain {d}" for d in DOMAINS], fontsize=11, fontweight='bold')
        ax.set_yticks(range(len(CONFIGS)))
        ax.set_yticklabels(CONFIGS, fontsize=11)

        for i, config in enumerate(CONFIGS):
            for j, domain in enumerate(DOMAINS):
                val = summary[config][domain]['mean']
                text_str = f'{val:.3f}' if val is not None else 'N/A'
                ax.text(j, i, text_str, ha='center', va='center', fontsize=10,
                        color='black' if (val is not None and 0.6 <= val <= 0.85) else 'white')

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('AUROC', fontsize=11)
        ax.set_title(f'H1 Ablation: AUROC by Pretrain Config x Domain (frac={target_frac:.2f})',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/experiment2_ablation_heatmap.png', dpi=150)
        plt.close()
    else:
        print("Notice: matplotlib not installed; skipping plot generation.")

    with open('outputs/experiment2_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Experiment 2 complete -> outputs/experiment2_ablation_heatmap.png and outputs/experiment2_summary.json")


if __name__ == '__main__':
    main()
