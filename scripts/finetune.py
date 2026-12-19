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


def load_split(domain, split_name, data_dir='outputs'):
    path = os.path.join(data_dir, f'domain_{domain}_{split_name}.npz')
    if not os.path.exists(path):
        if domain == 'C' and os.path.normpath(data_dir) != os.path.normpath('outputs'):
            raise FileNotFoundError(
                f"Refusing to fall back to v1 outputs/ for Domain C. Missing: {path}"
            )
        fallback = os.path.join('outputs', f'domain_{domain}_{split_name}.npz')
        if os.path.exists(fallback):
            path = fallback
        else:
            return None, None
    print(f"  [load] {domain}/{split_name} <- {path}")
    d = np.load(path, allow_pickle=True)
    return d['X'].astype(np.float32), d['y'].astype(np.int64)


def subsample_val_faults(X_val, y_val, label_frac, seed):
    """Same rule as sample_labeled: keep all normals, subsample fault windows.
    Uses a separate RNG stream (seed + 1000) so training draws stay identical."""
    if X_val is None or y_val is None or label_frac >= 1.0:
        return X_val, y_val
    rng = np.random.default_rng(seed + 1000)
    idx_n = np.where(y_val == 0)[0]
    idx_f = np.where(y_val > 0)[0]
    if len(idx_f) == 0:
        return X_val, y_val
    n_f = max(1, int(label_frac * len(idx_f)))
    keep = np.concatenate([idx_n, rng.choice(idx_f, size=min(n_f, len(idx_f)), replace=False)])
    return X_val[keep], y_val[keep]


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
                    smoke=False, norm='group', thaw_epoch=15, freeze_stems=False,
                    frozen_eval=True, init_mode='pretrained', no_val_select=False,
                    ckpt_dir='outputs/v2/checkpoints',
                    data_dir='outputs/v2', out_dir='outputs/v2'):
    """Fine-tune one (domain, pretrain_config, label_frac, seed) combination."""
    suffix = '_bn' if norm == 'batch' else ''
    model = MultiDomainModel(norm=norm).to(device)
    ckpt_path = None

    if init_mode == 'pretrained':
        ckpt_path = os.path.join(ckpt_dir, pretrain_config, f'seed{seed}{suffix}.pt')
        if not os.path.exists(ckpt_path):
            alt_path = os.path.join('outputs', 'checkpoints', pretrain_config, f'seed{seed}{suffix}.pt')
            if os.path.exists(alt_path):
                ckpt_path = alt_path
            else:
                print(f"Checkpoint not found: {ckpt_path} - skipping")
                return None
        print(f"  [ckpt] {ckpt_path}")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            ckpt = torch.load(ckpt_path, map_location=device)
        if 'encoder' in ckpt:
            model.encoder.load_state_dict(ckpt['encoder'])
        else:
            enc_state = {k.replace('encoder.', ''): v for k, v in ckpt.items() if k.startswith('encoder.')}
            if enc_state:
                model.encoder.load_state_dict(enc_state)
        stem_key = f'stem_{domain}'
        if stem_key in ckpt:
            getattr(model, stem_key).load_state_dict(ckpt[stem_key])
        else:
            stem_state = {k.replace(f'{stem_key}.', ''): v for k, v in ckpt.items() if k.startswith(f'{stem_key}.')}
            if stem_state:
                getattr(model, stem_key).load_state_dict(stem_state)
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = MultiDomainModel(norm=norm).to(device)

    # Load data
    if domain == 'A':
        X_ft, y_ft = load_split('A', 'finetune_fault', data_dir)
        X_tn, _ = load_split('A', 'train_normal', data_dir)
        X_val_n, _ = load_split('A', 'val_normal', data_dir)
        X_val_f, y_val_f = load_split('A', 'val_fault', data_dir)
        X_test_n, y_test_n = load_split('A', 'test_normal', data_dir)
        X_test_f, y_test_f = load_split('A', 'test_fault', data_dir)

        X_val = np.concatenate([X_val_n, X_val_f], axis=0) if (X_val_n is not None and X_val_f is not None) else None
        y_val = np.concatenate([np.zeros(len(X_val_n), dtype=np.int64), (y_val_f > 0).astype(np.int64)], axis=0) if (X_val_n is not None and X_val_f is not None) else None
        X_test = np.concatenate([X_test_n, X_test_f], axis=0) if (X_test_n is not None and X_test_f is not None) else None
        y_test = np.concatenate([np.zeros(len(X_test_n), dtype=np.int64), (y_test_f > 0).astype(np.int64)], axis=0) if (X_test_n is not None and X_test_f is not None) else None
        X_train, y_train = sample_labeled(X_ft, (y_ft > 0).astype(np.int64) if y_ft is not None else None, X_tn, label_frac, seed)

    elif domain == 'B':
        X_all, y_all_raw = load_split('B', 'train', data_dir)
        y_all = (y_all_raw > 0).astype(np.int64)
        X_ft = X_all[y_all > 0]
        y_ft = y_all[y_all > 0]
        X_tn = X_all[y_all == 0]

        X_val, y_val_raw = load_split('B', 'val', data_dir)
        y_val = (y_val_raw > 0).astype(np.int64)

        X_test, y_test_raw = load_split('B', 'test', data_dir)
        y_test = (y_test_raw > 0).astype(np.int64)

        X_train, y_train = sample_labeled(X_ft, y_ft, X_tn, label_frac, seed)

    elif domain == 'C':
        X_tn, y_tn = load_split('C', 'train_normal', data_dir)
        X_ft, y_ft = load_split('C', 'finetune_fault', data_dir)

        X_val, y_val_raw = load_split('C', 'val', data_dir)
        y_val = (y_val_raw > 0).astype(np.int64)

        X_test, y_test_raw = load_split('C', 'test', data_dir)
        y_test = (y_test_raw > 0).astype(np.int64)

        X_train, y_train = sample_labeled(X_ft, (y_ft > 0).astype(np.int64) if y_ft is not None else None, X_tn, label_frac, seed)
    else:
        raise ValueError(f"Unknown domain: {domain}")

    X_val, y_val = subsample_val_faults(X_val, y_val, label_frac, seed)
    n_train_fault = int(np.sum(y_train > 0))
    n_val_fault = int(np.sum(y_val > 0)) if y_val is not None else 0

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

    # Load domain C source mask (0=anomaly-free, 1=exp file) if available
    test_source = None
    if domain == 'C':
        c_test_path = os.path.join(data_dir, 'domain_C_test.npz')
        if os.path.exists(c_test_path):
            dc_meta = np.load(c_test_path, allow_pickle=True)
            if 'source' in dc_meta.files:
                test_source = dc_meta['source']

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

    # Record Fisher-only (epoch 0, no gradient updates) baseline AUROC
    fisher_auroc = evaluate(model, X_test, y_test, domain, device)

    # Compute pos_weight for class imbalance at low label fractions
    n_pos = max(1, int(np.sum(y_train > 0)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    pos_weight = torch.tensor([min(10.0, float(n_neg) / float(n_pos))], dtype=torch.float32, device=device)

    # Fine-tune: stem+head (or head only if freeze_stems) until thaw_epoch, then full model
    stem_module = getattr(model, f'stem_{domain}')
    head_module = getattr(model, f'head_{domain}')
    trainable_frozen_stage = (
        list(head_module.parameters()) if freeze_stems
        else list(stem_module.parameters()) + list(head_module.parameters())
    )
    optimizer_frozen = torch.optim.AdamW(trainable_frozen_stage, lr=5e-4, weight_decay=1e-4)
    optimizer_full = torch.optim.AdamW([
        {'params': trainable_frozen_stage, 'lr': 2e-4},
        {'params': model.encoder.parameters(), 'lr': 5e-5},
    ], weight_decay=1e-4)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    epochs = 3 if smoke else 40
    effective_thaw_epoch = 1 if smoke else thaw_epoch

    if freeze_stems:
        for p in stem_module.parameters():
            p.requires_grad = False

    best_val_auroc = -1.0
    if X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
        init_val_auroc = evaluate(model, X_val, y_val, domain, device)
        if not np.isnan(init_val_auroc):
            best_val_auroc = init_val_auroc
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    max_encoder_grad_frozen = 0.0
    max_encoder_grad_thawed = 0.0
    max_stem_grad_frozen = 0.0

    for epoch in range(epochs):
        encoder_is_frozen = (epoch < effective_thaw_epoch)
        for p in model.encoder.parameters():
            p.requires_grad = not encoder_is_frozen
        optimizer = optimizer_frozen if encoder_is_frozen else optimizer_full
        model.train()
        if encoder_is_frozen and frozen_eval:
            model.encoder.eval()  # disable encoder dropout (0.1) while frozen
        if freeze_stems and frozen_eval:
            stem_module.eval()

        idx = rng.permutation(len(X_train))
        for i in range(0, len(idx), 64):
            batch_idx = idx[i:i + 64]
            xb = torch.tensor(X_train[batch_idx], dtype=torch.float32).to(device)
            yb = torch.tensor(y_train[batch_idx], dtype=torch.float32).to(device)

            optimizer.zero_grad()
            logits = model(xb, domain)
            loss = criterion(logits, yb)
            loss.backward()
            for p in model.encoder.parameters():
                if p.grad is not None:
                    gn = float(p.grad.detach().norm().item())
                    if encoder_is_frozen:
                        if gn > max_encoder_grad_frozen:
                            max_encoder_grad_frozen = gn
                    else:
                        if gn > max_encoder_grad_thawed:
                            max_encoder_grad_thawed = gn
            if encoder_is_frozen:
                for p in stem_module.parameters():
                    if p.grad is not None:
                        sn = float(p.grad.detach().norm().item())
                        if sn > max_stem_grad_frozen:
                            max_stem_grad_frozen = sn
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if (not no_val_select) and X_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            val_auroc = evaluate(model, X_val, y_val, domain, device)
            if not np.isnan(val_auroc) and val_auroc >= best_val_auroc:
                best_val_auroc = val_auroc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    auroc = evaluate(model, X_test, y_test, domain, device)
    exp_only_auroc = None
    if test_source is not None and len(test_source) == len(y_test):
        mask_exp = (test_source == 1)
        if mask_exp.any() and len(np.unique(y_test[mask_exp])) >= 2:
            exp_only_auroc = evaluate(model, X_test[mask_exp], y_test[mask_exp], domain, device)

    # Save fine-tuned checkpoint under out_dir so v1 outputs are preserved
    tag = f'{init_mode}_thaw{effective_thaw_epoch}' + ('_frzstem' if freeze_stems else '')
    ckpt_out = os.path.join(
        out_dir, 'checkpoints',
        f'finetune_{pretrain_config}_{domain}_{tag}_frac{label_frac:.2f}_seed{seed}{suffix}.pt'
    )
    os.makedirs(os.path.dirname(ckpt_out), exist_ok=True)
    torch.save(best_state, ckpt_out)

    return {
        'auroc': auroc,
        'exp_only_auroc': exp_only_auroc,
        'fisher_auroc': fisher_auroc,
        'domain': domain,
        'pretrain': pretrain_config,
        'init_mode': init_mode,
        'no_val_select': no_val_select,
        'label_frac': label_frac,
        'seed': seed,
        'norm': norm,
        'thaw_epoch': effective_thaw_epoch,
        'freeze_stems': freeze_stems,
        'n_train_fault': n_train_fault,
        'n_val_fault': n_val_fault,
        'max_encoder_grad_frozen': max_encoder_grad_frozen,
        'max_encoder_grad_thawed': max_encoder_grad_thawed,
        'max_stem_grad_frozen': max_stem_grad_frozen,
        'checkpoint': ckpt_out
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help="Run smoke test")
    parser.add_argument('--norm', default='group', choices=['group', 'batch'], help="Normalization type")
    parser.add_argument('--init', default='pretrained', choices=['pretrained', 'scratch'], help="Initialization mode")
    parser.add_argument('--thaw_epoch', type=int, default=15, help="Epoch to unfreeze encoder (>=40 keeps frozen)")
    parser.add_argument('--freeze_stems', action='store_true', help="Freeze domain stem for head-only linear probe")
    parser.add_argument('--frozen_eval', type=int, default=1, choices=[0, 1], help="Set encoder to eval() while frozen (0 matches v1 dropout)")
    parser.add_argument('--no_val_select', action='store_true', help="Use final epoch instead of val AUROC selection")
    parser.add_argument('--ckpt-dir', default='outputs/v2/checkpoints', help="Pretrained checkpoint root")
    parser.add_argument('--data-dir', default='outputs/v2', help="Directory for preprocessed .npz splits (falls back to outputs/)")
    parser.add_argument('--out-dir', default='outputs/v2', help="Output directory for v2 results (preserves outputs/ v1)")
    parser.add_argument('--configs', nargs='*', default=None, help="Optional subset of pretrain configs")
    parser.add_argument('--domains', nargs='*', default=['A', 'B', 'C'], help="Domains to run")
    parser.add_argument('--fracs', nargs='*', type=float, default=None, help="Optional subset of label fractions")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} | init={args.init} | thaw_epoch={args.thaw_epoch} | "
          f"freeze_stems={args.freeze_stems} | frozen_eval={args.frozen_eval} | "
          f"no_val_select={args.no_val_select} | out_dir={args.out_dir}")
    seeds = [42] if args.smoke else SEEDS
    fracs = args.fracs if args.fracs else ([0.10] if args.smoke else LABEL_FRACTIONS)

    pretrain_configs = args.configs if args.configs else list(PRETRAIN_CONFIGS.keys())
    results = []

    for pretrain_config in pretrain_configs:
        for domain in args.domains:
            for frac in fracs:
                for seed in seeds:
                    result = finetune_domain(
                        domain, pretrain_config, frac, seed,
                        device, smoke=args.smoke, norm=args.norm,
                        thaw_epoch=args.thaw_epoch, freeze_stems=args.freeze_stems,
                        frozen_eval=bool(args.frozen_eval),
                        init_mode=args.init, no_val_select=args.no_val_select,
                        ckpt_dir=args.ckpt_dir,
                        data_dir=args.data_dir, out_dir=args.out_dir
                    )
                    if result:
                        results.append(result)
                        auroc_str = f"{result['auroc']:.4f}" if not np.isnan(result['auroc']) else "NaN"
                        exp_str = f" exp={result['exp_only_auroc']:.4f}" if result['exp_only_auroc'] is not None else ""
                        print(f"  AUROC {auroc_str}{exp_str} (fisher={result['fisher_auroc']:.4f}) | "
                              f"{pretrain_config} {domain} frac={frac:.2f} seed={seed} "
                              f"(n_tr_f={result['n_train_fault']}, n_va_f={result['n_val_fault']}, "
                              f"enc_grad_frz={result['max_encoder_grad_frozen']:.2e}, "
                              f"enc_grad_thw={result['max_encoder_grad_thawed']:.2e}, "
                              f"stem_grad_frz={result['max_stem_grad_frozen']:.2e})")

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, 'finetune_results.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Fine-tuning complete. Results saved -> {out_json}")


if __name__ == '__main__':
    main()
