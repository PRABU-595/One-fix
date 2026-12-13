"""
Shared TCN backbone with domain-specific stems and heads.
~126K shared encoder parameters.
Dilation schedule: (1,1,2,2) - padding = dilation for kernel_size=3.
GroupNorm preferred; fallback to BatchNorm if GroupNorm fails TFLite (Rule 7 applies).
"""
import os
import torch
import torch.nn as nn

PRETRAIN_CONFIGS = {
    'pretrain_all': ['A', 'B', 'C'],
    'pretrain_BC':  ['B', 'C'],
    'pretrain_AC':  ['A', 'C'],
    'pretrain_AB':  ['A', 'B'],
    'pretrain_A':   ['A'],
    'pretrain_B':   ['B'],
    'pretrain_C':   ['C'],
}


class TCNBlock(nn.Module):
    def __init__(self, channels, dilation, kernel_size=3, norm='group', num_groups=8):
        super().__init__()
        padding = dilation  # causal-equivalent: padding=dilation for kernel_size=3
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding=padding, dilation=dilation)
        if norm == 'group':
            self.norm1 = nn.GroupNorm(num_groups, channels)
            self.norm2 = nn.GroupNorm(num_groups, channels)
        else:
            self.norm1 = nn.BatchNorm1d(channels)
            self.norm2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        # x: [B, C, L]
        residual = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        # Trim to match residual length
        if out.shape[-1] != residual.shape[-1]:
            out = out[..., :residual.shape[-1]]
        out = self.act(out + residual)
        return out


class SharedTCNEncoder(nn.Module):
    """Shared backbone: [B, C_in, L] -> [B, 64]"""
    def __init__(self, in_channels=64, norm='group'):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, 64, kernel_size=1)
        dilations = [1, 1, 2, 2]
        self.blocks = nn.ModuleList([TCNBlock(64, d, norm=norm) for d in dilations])
        self.pool = nn.AdaptiveMaxPool1d(1)  # Max-pool to preserve transient bursts

    def forward(self, x):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.pool(x).squeeze(-1)  # [B, 64]
        return x


# -- Domain stems -------------------------------------------------------------

class StemA(nn.Module):
    """Domain A: [B, 257, N_frames] -> [B, 64, N_frames]"""
    def __init__(self, norm='group'):
        super().__init__()
        self.conv = nn.Conv1d(257, 64, kernel_size=1)
        self.norm = nn.GroupNorm(8, 64) if norm == 'group' else nn.BatchNorm1d(64)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class StemB(nn.Module):
    """Domain B: [B, 3, 257, N_frames] -> [B, 64, N_frames]
    Pointwise conv over freq axis per channel -> channel concat -> proj.
    For streaming RAM analysis: can process one frame at a time."""
    def __init__(self, norm='group'):
        super().__init__()
        self.freq_proj = nn.Conv2d(3, 64, kernel_size=(257, 1), groups=1)
        self.norm = nn.GroupNorm(8, 64) if norm == 'group' else nn.BatchNorm1d(64)
        self.act = nn.ReLU()

    def forward(self, x):
        # x: [B, 3, 257, N_frames]
        out = self.freq_proj(x)          # [B, 64, 1, N_frames]
        out = out.squeeze(2)             # [B, 64, N_frames]
        out = self.act(self.norm(out))
        return out


class StemC(nn.Module):
    """Domain C: [B, 8, 60] -> [B, 64, 60]"""
    def __init__(self, norm='group'):
        super().__init__()
        self.conv = nn.Conv1d(8, 64, kernel_size=1)
        self.norm = nn.GroupNorm(8, 64) if norm == 'group' else nn.BatchNorm1d(64)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


# -- Task heads ----------------------------------------------------------------

class AnomalyHead(nn.Module):
    """Supervised binary anomaly head."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 1)

    def forward(self, z):
        return self.fc(z).squeeze(-1)  # [B]


class ReconHead(nn.Module):
    """Unsupervised reconstruction head for autoencoder pretraining.
    Output shape matches encoder input (domain-dependent)."""
    def __init__(self, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, out_dim)
        self.act = nn.ReLU()

    def forward(self, z):
        return self.fc2(self.act(self.fc1(z)))


# -- Full multi-domain model ---------------------------------------------------

class MultiDomainModel(nn.Module):
    def __init__(self, norm='group'):
        super().__init__()
        self.norm = norm
        self.stem_A = StemA(norm=norm)
        self.stem_B = StemB(norm=norm)
        self.stem_C = StemC(norm=norm)
        self.encoder = SharedTCNEncoder(64, norm=norm)
        self.head_A = AnomalyHead()
        self.head_B = AnomalyHead()
        self.head_C = AnomalyHead()

    def forward(self, x, domain):
        if domain == 'A':
            z = self.encoder(self.stem_A(x))
            return self.head_A(z)
        elif domain == 'B':
            z = self.encoder(self.stem_B(x))
            return self.head_B(z)
        elif domain == 'C':
            z = self.encoder(self.stem_C(x))
            return self.head_C(z)
        else:
            raise ValueError(f"Unknown domain: {domain}")

    def get_embedding(self, x, domain):
        if domain == 'A':
            return self.encoder(self.stem_A(x))
        elif domain == 'B':
            return self.encoder(self.stem_B(x))
        elif domain == 'C':
            return self.encoder(self.stem_C(x))
        else:
            raise ValueError(f"Unknown domain: {domain}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_param_counts(model, path_txt='outputs/model_param_counts.txt',
                      path_env='outputs/model_param_counts.env'):
    """Write human-readable .txt AND machine-readable .env for parse_env()."""
    os.makedirs('outputs', exist_ok=True)

    encoder_params = count_params(model.encoder)
    total_A = count_params(model.stem_A) + encoder_params + count_params(model.head_A)
    total_B = count_params(model.stem_B) + encoder_params + count_params(model.head_B)
    total_C = count_params(model.stem_C) + encoder_params + count_params(model.head_C)

    # Human-readable
    with open(path_txt, 'w', encoding='utf-8') as f:
        f.write(f"Encoder (shared backbone): {encoder_params:,} params\n")
        f.write(f"Total Domain A (stem+enc+head): {total_A:,} params\n")
        f.write(f"Total Domain B (stem+enc+head): {total_B:,} params\n")
        f.write(f"Total Domain C (stem+enc+head): {total_C:,} params\n")
        stem_A_p = count_params(model.stem_A)
        stem_B_p = count_params(model.stem_B)
        stem_C_p = count_params(model.stem_C)
        head_p = count_params(model.head_A)
        f.write(f"\nStem A: {stem_A_p:,}  Stem B: {stem_B_p:,}  Stem C: {stem_C_p:,}\n")
        f.write(f"Head (each): {head_p:,}\n")
        f.write(f"Shared encoder fraction of domain A total: "
                f"{encoder_params / total_A * 100:.1f}%\n")

    # Machine-readable key=value for parse_env()
    with open(path_env, 'w', encoding='utf-8') as f:
        f.write(f"encoder_params={encoder_params}\n")
        f.write(f"total_params_domain_A={total_A}\n")
        f.write(f"total_params_domain_B={total_B}\n")
        f.write(f"total_params_domain_C={total_C}\n")

    print(f"Parameter counts saved to {path_txt} and {path_env}")
    return encoder_params, total_A, total_B, total_C


if __name__ == '__main__':
    model = MultiDomainModel(norm='group')
    enc, tA, tB, tC = save_param_counts(model)
    print(f"Encoder: {enc:,}  TotalA: {tA:,}  TotalB: {tB:,}  TotalC: {tC:,}")

    # Verify architecture with dummy inputs
    model.eval()
    with torch.no_grad():
        xA = torch.randn(2, 257, 17)
        xB = torch.randn(2, 3, 257, 33)
        xC = torch.randn(2, 8, 60)
        print("Domain A output:", model(xA, 'A').shape)  # [2]
        print("Domain B output:", model(xB, 'B').shape)  # [2]
        print("Domain C output:", model(xC, 'C').shape)  # [2]
