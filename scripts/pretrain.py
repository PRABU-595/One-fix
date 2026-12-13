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


def load_normal_data(domain, split='train', smoke=False):
    if domain == 'A':
        path = 'outputs/domain_A_train_normal.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'].astype(np.float32)  # [N, 257, N_frames]
    elif domain == 'B':
        path = 'outputs/domain_B_train.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'][d['y'] == 0].astype(np.float32)  # normal only
    elif domain == 'C':
        path = 'outputs/domain_C_train_normal.npz'
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}. Run preprocessing first.")
        d = np.load(path, allow_pickle=True)
        X = d['X'].astype(np.float32)  # [N, 8, 60]
    else:
        raise ValueError(f"Unknown domain: {domain}")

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


def pretrain_run(config_name, domains, seed, epochs, device, smoke=False, norm='group'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiDomainModel(norm=norm).to(device)

    datasets = {d: load_normal_data(d, smoke=smoke) for d in domains}

    autoencoders = {}
    domain_scales = {}
    for d in domains:
        recon_dim = int(np.prod(datasets[d].shape[1:]))
        autoencoders[d] = DomainAutoencoder(model, d, recon_dim=recon_dim, norm=norm).to(device)
        # Compute domain variance scale so no single domain dominates multi-domain gradients
        var_d = float(torch.var(datasets[d]).item())
        domain_scales[d] = max(var_d, 1e-4)

    params = list(model.encoder.parameters())
    for d in domains:
        stem = getattr(model, f'stem_{d}')
        params += list(stem.parameters())
        params += list(autoencoders[d].recon_head.parameters())

    # Multi-domain pretraining uses cosine schedule and joint optimization step
    lr = 1.5e-3 if len(domains) > 1 else 1e-3
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        joint_loss = torch.tensor(0.0, device=device)
        z_batches = []

        for domain in domains:
            X = datasets[domain]
            if len(X) == 0:
                continue
            batch_size = min(256, len(X))
            idx = torch.randperm(len(X))[:batch_size]
            batch = X[idx].to(device)

            # Denoising autoencoder objective
            noisy_batch = apply_temporal_mask(batch, mask_ratio=0.20 if len(domains) > 1 else 0.05)
            recon, z = autoencoders[domain](noisy_batch)
            target = batch.reshape(len(batch), -1)

            # Scale-normalized reconstruction loss per domain (unattenuated so domain stems get full gradient)
            loss_d = criterion(recon, target) / domain_scales[domain]
            joint_loss = joint_loss + loss_d
            z_batches.append(z)

        if len(domains) > 1 and z_batches:
            joint_loss = joint_loss + vicreg_latent_loss(z_batches)

        joint_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch < 3 or (epoch + 1) == epochs:
            print(f"[{config_name} seed={seed}] epoch {epoch+1}/{epochs} loss={joint_loss.item():.4f}")

    # Save checkpoint (Rule 7: append _bn suffix if norm == 'batch')
    suffix = '_bn' if norm == 'batch' else ''
    ckpt_dir = f'outputs/checkpoints/{config_name}'
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = f'{ckpt_dir}/seed{seed}{suffix}.pt'

    state_dict_payload = {
        'encoder': model.encoder.state_dict(),
        'config': config_name,
        'domains': domains,
        'seed': seed,
        'norm': norm,
    }
    for d in domains:
        state_dict_payload[f'stem_{d}'] = getattr(model, f'stem_{d}').state_dict()

    torch.save(state_dict_payload, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")
    return ckpt_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help="Run 1 seed, 3 epochs, subset")
    parser.add_argument('--norm', default='group', choices=['group', 'batch'], help="Normalization type")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    epochs = 3 if args.smoke else 100
    seeds = [42] if args.smoke else SEEDS

    for config_name, domains in PRETRAIN_CONFIGS.items():
        for seed in seeds:
            pretrain_run(config_name, domains, seed, epochs, device,
                         smoke=args.smoke, norm=args.norm)

    print("All pretraining runs complete.")


if __name__ == '__main__':
    main()
