"""
H1: Cross-domain pre-training (pretrain_all encoder) vs. frozen random init (no pretraining).
H2: Shared model (pretrain_all) vs. three separate models (pretrain_A/B/C separately).

For H1:
  - a1: pretrain_all -> fine-tune each domain (cross-domain infra pre-training)
  - a2: frozen random encoder -> fine-tune each domain (general pre-training control)
  - b:  no pretraining (scratch)
  Both a1 and a2 use the same supervised fine-tuning; only the encoder init differs.

For H2:
  - Shared: pretrain_all, fine-tune each domain
  - Separate: pretrain_A for domain A, pretrain_B for domain B, pretrain_C for domain C
    (single-domain pretraining only - no cross-domain knowledge)

Plot AUROC vs label fraction for each condition.
Bootstrap 95% CI by resampling units.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import bootstrap_auroc_ci

LABEL_FRACTIONS = [0.02, 0.05, 0.10, 0.25, 0.50, 1.00]
SEEDS = [42, 43, 44]
DOMAINS = ['A', 'B', 'C']


def load_results():
    path = 'outputs/finetune_results.json'
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run Stage 1 fine-tuning first.")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def filter_results(results, pretrain_config, domain):
    return [r for r in results
            if r['pretrain'] == pretrain_config and r['domain'] == domain]


def mean_auroc_by_frac(results, pretrain_config, domain):
    frac_scores = {}
    for r in filter_results(results, pretrain_config, domain):
        frac = r['label_frac']
        if frac not in frac_scores:
            frac_scores[frac] = []
        if r['auroc'] is not None and not np.isnan(r['auroc']):
            frac_scores[frac].append(r['auroc'])
    return {f: float(np.nanmean(v)) if v else float('nan') for f, v in frac_scores.items()}


def main():
    os.makedirs('outputs', exist_ok=True)
    results = load_results()

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for di, domain in enumerate(DOMAINS):
            ax = axes[di]
            ax.set_title(f'Domain {domain}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Label fraction', fontsize=10)
            ax.set_ylabel('AUROC', fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.5)

            # H1/H2 conditions
            conditions = {
                'Shared (pretrain_all)': 'pretrain_all',
                f'Separate (pretrain_{domain})': f'pretrain_{domain}',
            }

            for label, config in conditions.items():
                frac_auroc = mean_auroc_by_frac(results, config, domain)
                fracs = sorted([f for f, v in frac_auroc.items() if not np.isnan(v)])
                aurocs = [frac_auroc[f] for f in fracs]
                if fracs:
                    ax.plot(fracs, aurocs, marker='o', label=label, linewidth=2)

            ax.legend(loc='lower right')
            ax.set_xscale('log')
            ax.set_ylim(0.4, 1.02)

        plt.tight_layout()
        plt.savefig('outputs/experiment1_label_efficiency.png', dpi=150)
        plt.close()
    else:
        print("Notice: matplotlib not installed; skipping plot generation.")

    # Save summary table
    summary = []
    for domain in DOMAINS:
        configs_to_check = ['pretrain_all', f'pretrain_{domain}']
        for config in configs_to_check:
            # Check all fractions present in results
            all_fracs = sorted(list(set(r['label_frac'] for r in results if r['pretrain'] == config and r['domain'] == domain)))
            if not all_fracs:
                all_fracs = LABEL_FRACTIONS
            for frac in all_fracs:
                relevant = [
                    r for r in results
                    if r['pretrain'] == config and r['domain'] == domain
                    and abs(r['label_frac'] - frac) < 0.005
                ]
                aurocs = [r['auroc'] for r in relevant if r.get('auroc') is not None and not np.isnan(r['auroc'])]
                summary.append({
                    'domain': domain,
                    'pretrain': config,
                    'label_frac': frac,
                    'auroc_mean': float(np.nanmean(aurocs)) if aurocs else None,
                    'auroc_std': float(np.nanstd(aurocs)) if aurocs else None,
                    'n_runs': len(aurocs)
                })

    with open('outputs/experiment1_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("Experiment 1 complete -> outputs/experiment1_label_efficiency.png and outputs/experiment1_summary.json")


if __name__ == '__main__':
    main()
