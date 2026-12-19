"""
Phase 1 autoencoder pretraining on normal-only data.
Seven pretraining configurations per seed:
  pretrain_all:  domains A + B + C
  pretrain_BC:   domains B + C
  pretrain_AC:   domains A + C
  pretrain_AB:   domains A + B
  pretrain_A:    domain A only   (baseline for separate model)
  pretrain_B:    domain B only   (baseline for separate model)
  pretrain_C:    domain C only   (baseline for separate model)

Separate baselines (pretrain_A/B/C) use SINGLE-domain pretraining only -
they must NOT receive cross-domain pretraining, as that would bias H2.
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MultiDomainModel, ReconHead, PRETRAIN_CONFIGS

SEEDS = [42, 43, 44]


class DomainAutoencoder(nn.Module):
    def __init__(self, base_model, domain, recon_dim, norm='group'):
        super().__init__()
        self.base = base_model
        self.domain = domain
        self.recon_head = ReconHead(recon_dim)

    def forward(self, x):
        z = self.base.get_embedding(x, self.domain)
        recon = self.recon_head(z)
        return recon, z


def load_normal_data(domain, split='train', smoke=False, data_dir='outputs/v2'):
    if domain == 'A':
        path = os.path.join(data_dir, 'domain_A_train_normal.npz')
        if not os.path.exists(path):
            path = 'outputs/domain_A_train_normal.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'].astype(np.float32)  # [N, 257, N_frames]
    elif domain == 'B':
        path = os.path.join(data_dir, 'domain_B_train.npz')
        if not os.path.exists(path):
            path = 'outputs/domain_B_train.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'][d['y'] == 0].astype(np.float32)  # normal only
    elif domain == 'C':
        path = os.path.join(data_dir, 'domain_C_train_normal.npz')
        if not os.path.exists(path):
            if os.path.normpath(data_dir) != os.path.normpath('outputs'):
                raise FileNotFoundError(
                    f"Refusing to fall back to v1 outputs/ for Domain C. Missing: {path}"
                )
            path = 'outputs/domain_C_train_normal.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'].astype(np.float32)  # [N, 8, 60]
    else:
        raise ValueError(f"Unknown domain: {domain}")

    print(f"  [pretrain load] {domain} <- {path} shape={X.shape}")
    if smoke:
        X = X[:min(200, len(X))]
    return torch.tensor(X, dtype=torch.float32)


def apply_temporal_mask(batch, mask_ratio=0.20):
    """Mask random temporal frames to force dilated TCN blocks to learn cross-frame context."""
    masked = batch.clone()
    T = masked.shape[-1]
    n_mask = max(1, int(T * mask_ratio))
    mask_idx = torch.randperm(T, device=batch.device)[:n_mask]
    masked[..., mask_idx] = 0.0
    return masked


def vicreg_latent_loss(z_list):
    """
    Cross-domain latent variance & covariance regularization on concatenated embeddings.
    Multi-domain pretraining benefits from richer cross-domain batch diversity, preventing
    dimensional collapse in the 64-dim shared TCN representation.
    """
    z = torch.cat(z_list, dim=0)
    if len(z) < 4:
        return torch.tensor(0.0, device=z.device)
    z_centered = z - z.mean(dim=0, keepdim=True)
    std_z = torch.sqrt(z_centered.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std_z))

    cov = (z_centered.T @ z_centered) / max(1, (len(z) - 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / z.shape[1]
    return 0.15 * var_loss + 0.05 * cov_loss


def pretrain_run(config_name, domains, seed, steps, device, smoke=False, norm='group',
                 data_dir='outputs/v2', out_dir='outputs/v2',
                 mask_ratio=0.20, lr=1e-3, wd=1e-4, batch_size=128,
                 lam_var=0.15, lam_cov=0.05):
    """Matched pretraining: identical objective, mask ratio, LR, batch size, and step budget
    for all 7 configs (single-domain runs also receive VICReg var/cov regularization)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiDomainModel(norm=norm).to(device)

    datasets = {d: load_normal_data(d, smoke=smoke, data_dir=data_dir) for d in domains}

    autoencoders = {}
    domain_scales = {}
    for d in domains:
        recon_dim = int(np.prod(datasets[d].shape[1:]))
        autoencoders[d] = DomainAutoencoder(model, d, recon_dim=recon_dim, norm=norm).to(device)
        var_d = float(torch.var(datasets[d]).item())
        domain_scales[d] = max(var_d, 1e-4)

    params = list(model.encoder.parameters())
    for d in domains:
        stem = getattr(model, f'stem_{d}')
        params += list(stem.parameters())
        params += list(autoencoders[d].recon_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps))
    criterion = nn.MSELoss()

    def reg_loss_single(z):
        if len(z) < 4:
            return torch.tensor(0.0, device=z.device)
        z_c = z - z.mean(dim=0, keepdim=True)
        std_z = torch.sqrt(z_c.var(dim=0) + 1e-4)
        var_l = torch.mean(F.relu(1.0 - std_z))
        cov = (z_c.T @ z_c) / max(1, (len(z) - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_l = (off_diag ** 2).sum() / z.shape[1]
        return lam_var * var_l + lam_cov * cov_l

    last_recon_losses = {d: float('nan') for d in domains}
    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        joint_loss = torch.tensor(0.0, device=device)

        for domain in domains:
            X = datasets[domain]
            if len(X) == 0:
                continue
            bs = min(batch_size, len(X))
            idx = torch.randperm(len(X))[:bs]
            batch = X[idx].to(device)

            noisy_batch = apply_temporal_mask(batch, mask_ratio=mask_ratio)
            recon, z = autoencoders[domain](noisy_batch)
            target = batch.reshape(len(batch), -1)

            recon_d = criterion(recon, target) / domain_scales[domain]
            loss_d = recon_d + reg_loss_single(z)
            joint_loss = joint_loss + loss_d
            last_recon_losses[domain] = float(recon_d.detach().item())

        joint_loss = joint_loss / max(1, len(domains))
        joint_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % max(1, steps // 10) == 0 or step < 2 or (step + 1) == steps:
            recon_str = " ".join([f"{d}:{last_recon_losses[d]:.4f}" for d in domains])
            print(f"[{config_name} seed={seed}] step {step+1}/{steps} loss={joint_loss.item():.4f} recon=({recon_str})")

    # Save checkpoint under out_dir (preserves v1 checkpoints/)
    suffix = '_bn' if norm == 'batch' else ''
    ckpt_dir = os.path.join(out_dir, 'checkpoints', config_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f'seed{seed}{suffix}.pt')

    state_dict_payload = {
        'encoder': model.encoder.state_dict(),
        'config': config_name,
        'domains': domains,
        'seed': seed,
        'norm': norm,
        'pretrain_steps': steps,
        'mask_ratio': mask_ratio,
        'lr': lr,
        'batch_size': batch_size,
        'last_recon_losses': last_recon_losses,
    }
    for d in domains:
        state_dict_payload[f'stem_{d}'] = getattr(model, f'stem_{d}').state_dict()

    torch.save(state_dict_payload, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")
    return ckpt_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help="Run 1 seed, 3 steps, subset")
    parser.add_argument('--norm', default='group', choices=['group', 'batch'], help="Normalization type")
    parser.add_argument('--pretrain_steps', type=int, default=3000, help="Gradient updates per config/seed (default 3000)")
    parser.add_argument('--mask_ratio', type=float, default=0.20, help="Temporal frame mask ratio (matched across all configs)")
    parser.add_argument('--lr', type=float, default=1e-3, help="AdamW learning rate (matched across all configs)")
    parser.add_argument('--batch_size', type=int, default=128, help="Batch size per domain per step")
    parser.add_argument('--data-dir', default='outputs/v2', help="Directory for preprocessed .npz splits")
    parser.add_argument('--out-dir', default='outputs/v2', help="Output directory for checkpoints (preserves outputs/)")
    parser.add_argument('--configs', nargs='*', default=None, help="Optional subset of configs (e.g. pretrain_all)")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} | steps={args.pretrain_steps} | mask={args.mask_ratio} | lr={args.lr} | bs={args.batch_size}")
    steps = 3 if args.smoke else args.pretrain_steps
    seeds = [42] if args.smoke else SEEDS

    target_configs = args.configs if args.configs else list(PRETRAIN_CONFIGS.keys())
    for config_name in target_configs:
        domains = PRETRAIN_CONFIGS[config_name]
        for seed in seeds:
            pretrain_run(config_name, domains, seed, steps, device,
                         smoke=args.smoke, norm=args.norm,
                         data_dir=args.data_dir, out_dir=args.out_dir,
                         mask_ratio=args.mask_ratio, lr=args.lr, batch_size=args.batch_size)

    print("All pretraining runs complete.")


if __name__ == '__main__':
    main()
