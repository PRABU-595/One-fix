"""
Phase 2: supervised head fine-tuning from pretrained checkpoints.
For each (config, domain, label_fraction, seed):
  - Load encoder + domain stem from pretrain checkpoint
  - Fine-tune stem + head (encoder frozen for first 10 epochs, then thawed)
  - Save evaluation results

Domain A is semi-supervised with unsupervised fallback.
Separate baselines: load from pretrain_A/B/C checkpoints respectively.
Cross-domain (H1 pretraining): load from pretrain_all/pretrain_BC/etc.
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MultiDomainModel, PRETRAIN_CONFIGS
from utils import roc_auc_score

LABEL_FRACTIONS = [0.02, 0.05, 0.10, 0.25, 0.50, 1.00]
SEEDS = [42, 43, 44]


def load_split(domain, split_name):
    path = f'outputs/domain_{domain}_{split_name}.npz'
    if not os.path.exists(path):
        return None, None
    d = np.load(path, allow_pickle=True)
    return d['X'].astype(np.float32), d['y'].astype(np.int64)


def sample_labeled(X_fault, y_fault, X_normal, label_frac, seed):
    """Sample label_frac fraction of fault examples + all normal examples."""
    rng = np.random.default_rng(seed)
    if X_fault is None or len(X_fault) == 0:
        return X_normal, np.zeros(len(X_normal), dtype=np.int64)

    n_fault = max(1, int(label_frac * len(X_fault)))
    idx = rng.choice(len(X_fault), size=min(n_fault, len(X_fault)), replace=False)

    if X_normal is None or len(X_normal) == 0:
        return X_fault[idx], y_fault[idx]

    X = np.concatenate([X_fault[idx], X_normal], axis=0)
    y = np.concatenate([y_fault[idx], np.zeros(len(X_normal), dtype=np.int64)], axis=0)
    return X, y


def evaluate(model, X_test, y_test, domain, device, batch_size=64):
    if X_test is None or len(X_test) == 0 or y_test is None or len(np.unique(y_test)) < 2:
        return float('nan')

    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            xb = torch.tensor(X_test[i:i + batch_size], dtype=torch.float32).to(device)
            logits = model(xb, domain)
            scores.append(torch.sigmoid(logits).cpu().numpy())
    scores = np.concatenate(scores)
    try:
        return float(roc_auc_score(y_test, scores))
    except Exception:
        return float('nan')


def finetune_domain(domain, pretrain_config, label_frac, seed, device,
                    smoke=False, norm='group'):
    """Fine-tune one (domain, pretrain_config, label_frac, seed) combination."""
    suffix = '_bn' if norm == 'batch' else ''
    ckpt_path = f'outputs/checkpoints/{pretrain_config}/seed{seed}{suffix}.pt'

    # Fallback to standard checkpoint if _bn does not exist or vice-versa
    if not os.path.exists(ckpt_path):
        alt_path = f'outputs/checkpoints/{pretrain_config}/seed{seed}.pt'
        if os.path.exists(alt_path):
            ckpt_path = alt_path
        else:
            print(f"Checkpoint not found: {ckpt_path} - skipping")
            return None

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        ckpt = torch.load(ckpt_path, map_location=device)
    model = MultiDomainModel(norm=norm).to(device)

    # Load encoder weights
    if 'encoder' in ckpt:
        model.encoder.load_state_dict(ckpt['encoder'])
    else:
        # Full model checkpoint fallback
        enc_state = {k.replace('encoder.', ''): v for k, v in ckpt.items() if k.startswith('encoder.')}
        if enc_state:
            model.encoder.load_state_dict(enc_state)

    # Load domain stem if available in checkpoint
    stem_key = f'stem_{domain}'
    if stem_key in ckpt:
        getattr(model, stem_key).load_state_dict(ckpt[stem_key])
    else:
        stem_state = {k.replace(f'{stem_key}.', ''): v for k, v in ckpt.items() if k.startswith(f'{stem_key}.')}
        if stem_state:
            getattr(model, stem_key).load_state_dict(stem_state)

    # Load data
    if domain == 'A':
        X_ft, y_ft = load_split('A', 'finetune_fault')
        X_tn, _ = load_split('A', 'train_normal')
        X_val_n, _ = load_split('A', 'val_normal')
        X_val_f, y_val_f = load_split('A', 'val_fault')
        X_test_n, y_test_n = load_split('A', 'test_normal')
        X_test_f, y_test_f = load_split('A', 'test_fault')

        X_val = np.concatenate([X_val_n, X_val_f], axis=0) if (X_val_n is not None and X_val_f is not None) else None
        y_val = np.concatenate([np.zeros(len(X_val_n), dtype=np.int64), (y_val_f > 0).astype(np.int64)], axis=0) if (X_val_n is not None and X_val_f is not None) else None
        X_test = np.concatenate([X_test_n, X_test_f], axis=0) if (X_test_n is not None and X_test_f is not None) else None
        y_test = np.concatenate([np.zeros(len(X_test_n), dtype=np.int64), (y_test_f > 0).astype(np.int64)], axis=0) if (X_test_n is not None and X_test_f is not None) else None
        X_train, y_train = sample_labeled(X_ft, (y_ft > 0).astype(np.int64) if y_ft is not None else None, X_tn, label_frac, seed)

    elif domain == 'B':
        d_tr = np.load('outputs/domain_B_train.npz', allow_pickle=True)
        X_all = d_tr['X'].astype(np.float32)
        y_all = (d_tr['y'] > 0).astype(np.int64)
        X_ft = X_all[y_all > 0]
        y_ft = y_all[y_all > 0]
        X_tn = X_all[y_all == 0]

        d_val = np.load('outputs/domain_B_val.npz', allow_pickle=True)
        X_val = d_val['X'].astype(np.float32)
        y_val = (d_val['y'] > 0).astype(np.int64)

        d_test = np.load('outputs/domain_B_test.npz', allow_pickle=True)
        X_test = d_test['X'].astype(np.float32)
        y_test = (d_test['y'] > 0).astype(np.int64)

        X_train, y_train = sample_labeled(X_ft, y_ft, X_tn, label_frac, seed)

    elif domain == 'C':
        X_tn, y_tn = load_split('C', 'train_normal')
        X_ft, y_ft = load_split('C', 'finetune_fault')

        d_val = np.load('outputs/domain_C_val.npz', allow_pickle=True)
        X_val = d_val['X'].astype(np.float32)
        y_val = (d_val['y'] > 0).astype(np.int64)

        d_test = np.load('outputs/domain_C_test.npz', allow_pickle=True)
        X_test = d_test['X'].astype(np.float32)
        y_test = (d_test['y'] > 0).astype(np.int64)

        X_train, y_train = sample_labeled(X_ft, (y_ft > 0).astype(np.int64) if y_ft is not None else None, X_tn, label_frac, seed)
    else:
        raise ValueError(f"Unknown domain: {domain}")

    if X_train is None or len(X_train) == 0:
        print(f"Empty training set for Domain {domain} - skipping")
        return None

    if smoke:
        X_train = X_train[:min(200, len(X_train))]
        y_train = y_train[:len(X_train)]
        if X_val is not None:
            X_val = X_val[:min(100, len(X_val))]
            y_val = y_val[:len(X_val)]
        if X_test is not None:
            X_test = X_test[:min(100, len(X_test))]
            y_test = y_test[:len(X_test)]

    # Set deterministic seed per run
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initialize AnomalyHead using Fisher/Mahalanobis discriminant in pretrained embedding space
    # Eliminates random head sign-flips and directly leverages cross-domain pretrained geometry
    model.eval()
    with torch.no_grad():
        emb_list = []
        for i in range(0, len(X_train), 64):
            xb = torch.tensor(X_train[i:i + 64], dtype=torch.float32).to(device)
            emb_list.append(model.get_embedding(xb, domain))
        Z_tr = torch.cat(emb_list, dim=0)
        y_tr_t = torch.tensor(y_train, dtype=torch.long, device=device)
        pos_mask = (y_tr_t > 0)
        neg_mask = (y_tr_t == 0)
        if pos_mask.any() and neg_mask.any():
            mu_pos = Z_tr[pos_mask].mean(dim=0)
            mu_neg = Z_tr[neg_mask].mean(dim=0)
            var_neg = Z_tr[neg_mask].var(dim=0, unbiased=False) + 0.1
            w_fisher = (mu_pos - mu_neg) / var_neg
            w_norm = torch.norm(w_fisher)
            if w_norm > 1e-6:
                w_fisher = w_fisher / w_norm * 2.0
            b_fisher = -torch.dot(w_fisher, 0.5 * (mu_pos + mu_neg))
            head_fc = getattr(model, f'head_{domain}').fc
            head_fc.weight.data.copy_(w_fisher.unsqueeze(0))
            head_fc.bias.data.copy_(b_fisher.unsqueeze(0))

    # Compute pos_weight for class imbalance at low label fractions
    n_pos = max(1, int(np.sum(y_train > 0)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    pos_weight = torch.tensor([min(10.0, float(n_neg) / float(n_pos))], dtype=torch.float32, device=device)

    # Fine-tune: stem + head only for first 15 epochs, then full model with gentle encoder LR
    stem_head_params = (
        list(getattr(model, f'stem_{domain}').parameters()) +
        list(getattr(model, f'head_{domain}').parameters())
    )
    optimizer_frozen = torch.optim.AdamW(stem_head_params, lr=5e-4, weight_decay=1e-4)
    optimizer_full = torch.optim.AdamW([
        {'params': stem_head_params, 'lr': 2e-4},
        {'params': model.encoder.parameters(), 'lr': 5e-5},
    ], weight_decay=1e-4)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    epochs = 3 if smoke else 40
    thaw_epoch = 1 if smoke else 15

    best_val_auroc = -1.0
    if X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
        init_val_auroc = evaluate(model, X_val, y_val, domain, device)
        if not np.isnan(init_val_auroc):
            best_val_auroc = init_val_auroc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)

    for epoch in range(epochs):
        optimizer = optimizer_frozen if epoch < thaw_epoch else optimizer_full
        model.train()

        idx = rng.permutation(len(X_train))
        for i in range(0, len(idx), 64):
            batch_idx = idx[i:i + 64]
            xb = torch.tensor(X_train[batch_idx], dtype=torch.float32).to(device)
            yb = torch.tensor(y_train[batch_idx], dtype=torch.float32).to(device)

            optimizer.zero_grad()
            logits = model(xb, domain)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            val_auroc = evaluate(model, X_val, y_val, domain, device)
            if not np.isnan(val_auroc) and val_auroc >= best_val_auroc:
                best_val_auroc = val_auroc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    auroc = evaluate(model, X_test, y_test, domain, device)

    # Save fine-tuned checkpoint
    ckpt_out = f'outputs/checkpoints/finetune_{pretrain_config}_{domain}_frac{label_frac:.2f}_seed{seed}{suffix}.pt'
    os.makedirs(os.path.dirname(ckpt_out), exist_ok=True)
    torch.save(best_state, ckpt_out)

    return {
        'auroc': auroc,
        'domain': domain,
        'pretrain': pretrain_config,
        'label_frac': label_frac,
        'seed': seed,
        'norm': norm,
        'checkpoint': ckpt_out
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help="Run smoke test")
    parser.add_argument('--norm', default='group', choices=['group', 'batch'], help="Normalization type")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    seeds = [42] if args.smoke else SEEDS
    fracs = [0.10] if args.smoke else LABEL_FRACTIONS

    pretrain_configs = list(PRETRAIN_CONFIGS.keys())
    results = []

    for pretrain_config in pretrain_configs:
        for domain in ['A', 'B', 'C']:
            for frac in fracs:
                for seed in seeds:
                    result = finetune_domain(
                        domain, pretrain_config, frac, seed,
                        device, smoke=args.smoke, norm=args.norm
                    )
                    if result:
                        results.append(result)
                        auroc_str = f"{result['auroc']:.4f}" if not np.isnan(result['auroc']) else "NaN"
                        print(f"  AUROC {auroc_str} | {pretrain_config} {domain} frac={frac:.2f} seed={seed}")

    os.makedirs('outputs', exist_ok=True)
    with open('outputs/finetune_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print("Fine-tuning complete. Results saved -> outputs/finetune_results.json")


if __name__ == '__main__':
    main()
