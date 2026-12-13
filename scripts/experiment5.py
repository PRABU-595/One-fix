"""
Compute bootstrap 95% CI for all key hypotheses.
Resamples UNITS (scenario blocks for A, 30-second recordings for B, experiment files for C).
Single-class guard before every roc_auc_score call.
"""
import glob
import json
import os
import sys
import warnings
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import bootstrap_auroc_ci, parse_env, roc_auc_score
from model import MultiDomainModel

SEEDS = [42, 43, 44]


def evaluate_with_ci(model, X_by_unit, y_by_unit, domain, device):
    """Score each unit, then bootstrap CI."""
    model.eval()
    score_by_unit = []
    true_by_unit = []

    for X_unit, y_unit in zip(X_by_unit, y_by_unit):
        X_arr = np.asarray(X_unit, dtype=np.float32)
        y_arr = (np.asarray(y_unit) > 0).astype(np.int64)
        if len(X_arr) == 0:
            continue
        if domain in ('A', 'C') and X_arr.ndim == 2:
            X_arr = np.expand_dims(X_arr, 0)
        elif domain == 'B' and X_arr.ndim == 3:
            X_arr = np.expand_dims(X_arr, 0)

        with torch.no_grad():
            xb = torch.tensor(X_arr, dtype=torch.float32).to(device)
            logits = model(xb, domain)
            s = torch.sigmoid(logits).cpu().numpy()
            s = np.atleast_1d(s)
        score_by_unit.append(s)
        true_by_unit.append(np.atleast_1d(y_arr))

    if not true_by_unit:
        return float('nan'), float('nan'), float('nan')

    all_y = np.concatenate(true_by_unit)
    all_s = np.concatenate(score_by_unit)
    if len(np.unique(all_y)) < 2:
        return float('nan'), float('nan'), float('nan')

    try:
        point = float(roc_auc_score(all_y, all_s))
    except Exception:
        point = float('nan')

    lo, hi = bootstrap_auroc_ci(true_by_unit, score_by_unit)
    return point, lo, hi


def find_checkpoint(config, domain, seed):
    patterns = [
        f'outputs/checkpoints/finetune_{config}_{domain}_frac1.00_seed{seed}*.pt',
        f'outputs/checkpoints/finetune_{config}_{domain}_frac0.10_seed{seed}*.pt',
        f'outputs/checkpoints/{config}/seed{seed}*.pt',
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    return None


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Experiment 5 on: {device}")
    results = {}

    for domain in ['A', 'B', 'C']:
        byunit_path = f'outputs/domain_{domain}_test_byunit.npz'
        if not os.path.exists(byunit_path):
            print(f"Skipping Domain {domain}: {byunit_path} not found.")
            continue

        d = np.load(byunit_path, allow_pickle=True)
        X_by_unit = list(d['unit_X'])
        y_by_unit = list(d['unit_y'])

        for config in ['pretrain_all', f'pretrain_{domain}']:
            for seed in SEEDS:
                ckpt_path = find_checkpoint(config, domain, seed)
                if not ckpt_path:
                    continue

                ckpt = torch.load(ckpt_path, map_location=device)
                norm = ckpt.get('norm', 'group') if isinstance(ckpt, dict) and 'norm' in ckpt else 'group'
                model = MultiDomainModel(norm=norm).to(device)

                if isinstance(ckpt, dict) and 'encoder' in ckpt:
                    model.encoder.load_state_dict(ckpt['encoder'])
                    stem_key = f'stem_{domain}'
                    if stem_key in ckpt:
                        getattr(model, stem_key).load_state_dict(ckpt[stem_key])
                else:
                    model.load_state_dict(ckpt, strict=False)

                point, lo, hi = evaluate_with_ci(model, X_by_unit, y_by_unit, domain, device)
                key = f'{config}_{domain}_seed{seed}'
                results[key] = {
                    'auroc': point,
                    'ci_lo': lo,
                    'ci_hi': hi,
                    'checkpoint': ckpt_path
                }
                pt_s = f"{point:.4f}" if (point is not None and not np.isnan(point)) else "NaN"
                lo_s = f"{lo:.4f}" if (lo is not None and not np.isnan(lo)) else "NaN"
                hi_s = f"{hi:.4f}" if (hi is not None and not np.isnan(hi)) else "NaN"
                print(f"{key}: {pt_s} [{lo_s}, {hi_s}]")

    with open('outputs/experiment5_bootstrap_ci.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print("Experiment 5 complete -> outputs/experiment5_bootstrap_ci.json")


if __name__ == '__main__':
    main()
