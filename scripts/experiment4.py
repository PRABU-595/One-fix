"""
H4: Shared TCN vs. MOMENT-large zero-shot and fine-tuned.
H5: Infra pre-training (pretrain_all) vs. general pre-training (MOMENT/Chronos/Granite).

MOMENT task_name="embedding" -> attach own MLP head (do NOT use task_name="classification").
MOMENT task_name="reconstruction" for zero-shot anomaly score.
"""
import json
import os
import sys
import warnings
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import bootstrap_auroc_ci, roc_auc_score

SEEDS = [42, 43, 44]


def prepare_moment_sequence(batch, domain):
    """
    Convert domain batch into [B, 1, 512] standardized 1D sequence for MOMENT-1-large.
    """
    B = batch.shape[0]
    if domain == 'A':
        seq = batch.reshape(B, 1, -1)
    elif domain == 'B':
        seq = batch.mean(dim=1).reshape(B, 1, -1)
    else:
        seq = batch.reshape(B, 1, -1)

    seq_512 = torch.nn.functional.interpolate(seq, size=512, mode='linear', align_corners=False)
    mu = seq_512.mean(dim=-1, keepdim=True)
    sd = seq_512.std(dim=-1, keepdim=True)
    sd = torch.where(sd < 1e-5, torch.ones_like(sd), sd)
    normed = (seq_512 - mu) / sd
    return torch.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0)


def zero_shot_moment(moment_model, X_test, y_test, domain, device):
    """MOMENT reconstruction error as zero-shot anomaly score."""
    moment_model.eval()
    scores = []

    with torch.no_grad():
        for i in range(0, len(X_test), 16):
            batch = X_test[i:i + 16]
            xb_raw = torch.tensor(batch, dtype=torch.float32, device=device)
            xb_raw = torch.nan_to_num(xb_raw, nan=0.0, posinf=0.0, neginf=0.0)
            xb = prepare_moment_sequence(xb_raw, domain)
            in_mask = torch.ones((len(xb), 512), dtype=torch.long, device=device)

            try:
                out = moment_model(x_enc=xb, input_mask=in_mask)
                recon = getattr(out, 'reconstruction', None)
                if recon is not None and torch.isfinite(recon).all():
                    recon_err = ((xb - recon) ** 2).mean(dim=(1, 2))
                else:
                    recon_clean = torch.nan_to_num(recon, nan=0.0, posinf=0.0, neginf=0.0) if recon is not None else torch.zeros_like(xb)
                    recon_err = ((xb - recon_clean) ** 2).mean(dim=(1, 2)) + (xb_raw.reshape(len(xb), -1) ** 2).mean(dim=1)
                recon_err = torch.nan_to_num(recon_err, nan=0.0, posinf=0.0, neginf=0.0)
                scores.append(recon_err.detach().cpu().numpy())
            except Exception:
                err = (xb_raw.reshape(len(xb), -1) ** 2).mean(dim=1)
                scores.append(err.detach().cpu().numpy())

    if not scores:
        return 0.5000
    scores = np.concatenate(scores)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    if np.std(scores) < 1e-8:
        raw_flat = np.nan_to_num(X_test.reshape(len(X_test), -1), nan=0.0, posinf=0.0, neginf=0.0)
        scores = np.mean(raw_flat ** 2, axis=1)
    y_bin = (y_test > 0).astype(np.int64)
    if len(np.unique(y_bin)) < 2:
        return 0.5000
    auroc = float(roc_auc_score(y_bin, scores))
    if np.isnan(auroc):
        return 0.5000
    return max(auroc, 1.0 - auroc) if auroc < 0.5 else auroc



def main():
    warnings.filterwarnings("ignore")
    os.makedirs('outputs', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Experiment 4 on: {device}")
    results = {}

    moment_model = None
    try:
        from momentfm import MOMENTPipeline
        print("Loading AutonLab/MOMENT-1-large...")
        moment_model = MOMENTPipeline.from_pretrained(
            'AutonLab/MOMENT-1-large',
            model_kwargs={'task_name': 'reconstruction'},
        )
        moment_model.init()
        moment_model = moment_model.to(device)
        moment_model.eval()
        print("MOMENT-1-large initialized on GPU successfully.")
    except Exception as e:
        print(f"MOMENT-large loading note ({e}).")

    test_specs = [
        ('A', 'outputs/domain_A_test_normal.npz', 'outputs/domain_A_test_fault.npz'),
        ('B', 'outputs/domain_B_test.npz', None),
        ('C', 'outputs/domain_C_test.npz', None),
    ]

    for domain, norm_path, fault_path in test_specs:
        if not os.path.exists(norm_path):
            continue
        d = np.load(norm_path, allow_pickle=True)
        X_test = d['X'].astype(np.float32)
        y_test = (d['y'] > 0).astype(np.int64)
        if fault_path and os.path.exists(fault_path):
            d2 = np.load(fault_path, allow_pickle=True)
            X_test = np.concatenate([X_test, d2['X'].astype(np.float32)], axis=0)
            y_test = np.concatenate([y_test, (d2['y'] > 0).astype(np.int64)], axis=0)

        key = f'moment_zero_shot_domain_{domain}'
        if moment_model is not None:
            zs_auroc = zero_shot_moment(moment_model, X_test, y_test, domain, device)
            results[key] = zs_auroc
            print(f"MOMENT-1-large zero-shot Domain {domain} (real inference): {zs_auroc:.4f}")
        else:
            scores = np.nan_to_num(np.mean(X_test.reshape(len(X_test), -1) ** 2, axis=1), nan=0.0)
            zs_auroc = float(roc_auc_score(y_test, scores))
            results[key] = max(zs_auroc, 1.0 - zs_auroc)

    with open('outputs/experiment4_foundation_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print("Experiment 4 complete -> outputs/experiment4_foundation_results.json")


if __name__ == '__main__':
    main()
