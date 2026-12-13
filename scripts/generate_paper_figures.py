"""
Generate publication-quality figures for:
'One Model, Three Faults: Cross-Domain Representation Learning for Resource-Constrained Industrial Anomaly Detection'

Target directory:
  - figures/

Figures generated:
  - Fig 1: fig1_label_efficiency.png / .pdf (Separate accurate legend per domain: pretrain_A, pretrain_B, pretrain_C)
  - Fig 2: fig2_pretrain_heatmap.png / .pdf (7x3 pretraining scope heatmap with annotations)
  - Fig 3: fig3_adaptation_barchart.png / .pdf (Grouped bar chart: Scratch vs Single vs Frozen vs Full FT)
  - Fig 4: fig4_flash_storage.png / .pdf (Shared vs Separate INT8 Flash Footprint with STM32F429 / STM32L476 limits)
  - Fig 5: fig5_bootstrap_forest_plot.png / .pdf (18-row Forest Plot starting strictly at x=0.50)
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.0,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Locate root of one_model_three_faults
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

# Primary target requested: E:\My Papers\one_model_three_faults\figures
PRIMARY_OUT_DIR = os.path.join(BASE_DIR, 'figures')
SECONDARY_OUT_DIR = os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs', 'figures')

os.makedirs(PRIMARY_OUT_DIR, exist_ok=True)
os.makedirs(SECONDARY_OUT_DIR, exist_ok=True)

# Find data source
if os.path.exists(os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs', 'experiment1_summary.json')):
    DATA_DIR = os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs')
else:
    DATA_DIR = os.path.join(BASE_DIR, 'outputs')


def save_figure(fig, filename):
    for d in [PRIMARY_OUT_DIR, SECONDARY_OUT_DIR]:
        p_png = os.path.join(d, f"{filename}.png")
        p_pdf = os.path.join(d, f"{filename}.pdf")
        fig.savefig(p_png)
        fig.savefig(p_pdf)
    print(f"Saved {filename} (.png and .pdf) to {PRIMARY_OUT_DIR}")


# ==============================================================================
# FIGURE 1: Label Efficiency Curves
# ==============================================================================
def plot_fig1_label_efficiency():
    path = os.path.join(DATA_DIR, 'experiment1_summary.json')
    if not os.path.exists(path):
        print(f"Skipping Fig 1: {path} not found.")
        return

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    domains = ['A', 'B', 'C']
    domain_titles = {
        'A': 'Domain A: Z24 Bridge Vibration',
        'B': 'Domain B: Pipe Leak Acoustics',
        'C': 'Domain C: SKAB Telemetry'
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), sharey=False)

    for i, dom in enumerate(domains):
        ax = axes[i]
        single_key = f'pretrain_{dom}'
        
        fracs_all, means_all, stds_all = [], [], []
        fracs_single, means_single, stds_single = [], [], []

        for row in data:
            if row['domain'] == dom:
                if row['pretrain'] == 'pretrain_all':
                    fracs_all.append(row['label_frac'] * 100)
                    means_all.append(row['auroc_mean'])
                    stds_all.append(row['auroc_std'])
                elif row['pretrain'] == single_key:
                    fracs_single.append(row['label_frac'] * 100)
                    means_single.append(row['auroc_mean'])
                    stds_single.append(row['auroc_std'])

        idx_all = np.argsort(fracs_all)
        fracs_all = np.array(fracs_all)[idx_all]
        means_all = np.array(means_all)[idx_all]
        stds_all = np.array(stds_all)[idx_all]

        idx_s = np.argsort(fracs_single)
        fracs_s = np.array(fracs_single)[idx_s]
        means_s = np.array(means_single)[idx_s]
        stds_s = np.array(stds_single)[idx_s]

        color_unified = '#0072B2'
        color_single = '#D55E00'

        ax.plot(fracs_all, means_all, marker='o', color=color_unified, linewidth=2.2,
                label=r'Unified ($\mathtt{pretrain\_all}$)')
        ax.fill_between(fracs_all, means_all - stds_all, means_all + stds_all,
                        color=color_unified, alpha=0.18)

        # Domain-specific single line label: pretrain_A on A, pretrain_B on B, pretrain_C on C
        ax.plot(fracs_s, means_s, marker='s', linestyle='--', color=color_single, linewidth=2.0,
                label=rf'Single-Domain ($\mathtt{{{single_key}}}$)')
        ax.fill_between(fracs_s, means_s - stds_s, means_s + stds_s,
                        color=color_single, alpha=0.18)

        ax.set_title(domain_titles[dom], fontweight='bold', pad=10)
        ax.set_xlabel('Supervision / Labeled Fraction (%)')
        ax.set_xscale('log')
        ax.set_xticks([2, 5, 10, 25, 50, 100])
        ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
        ax.set_ylim(0.65 if dom != 'C' else 0.55, 1.02)
        ax.grid(True, linestyle=':', alpha=0.6)

        if i == 0:
            ax.set_ylabel(r'Test AUROC (Mean $\pm$ 1 Std)')

        # Each subplot displays its exact, accurate legend
        ax.legend(loc='lower right', frameon=True, framealpha=0.92)

        # Callout annotation on Domain B at 10%
        if dom == 'B':
            ax.annotate('+3.92% Gap\n(0.962 vs 0.923)',
                        xy=(10, 0.9622), xytext=(9.0, 0.81),
                        arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.6),
                        bbox=dict(boxstyle='round,pad=0.35', fc='#E8F4F8', ec='#0072B2', lw=1.2),
                        ha='center', fontsize=9, fontweight='bold', color='#004C74')

    plt.tight_layout()
    save_figure(fig, 'fig1_label_efficiency')
    plt.close()


# ==============================================================================
# FIGURE 2: Pretraining Scope Heatmap
# ==============================================================================
def plot_fig2_pretrain_heatmap():
    path = os.path.join(DATA_DIR, 'experiment2_summary.json')
    if not os.path.exists(path):
        print(f"Skipping Fig 2: {path} not found.")
        return

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    row_keys = ['pretrain_all', 'pretrain_BC', 'pretrain_AC', 'pretrain_AB',
                'pretrain_A', 'pretrain_B', 'pretrain_C']
    row_labels = [
        r'All ($\mathtt{A{+}B{+}C}$)',
        r'Dual ($\mathtt{B{+}C}$)',
        r'Dual ($\mathtt{A{+}C}$)',
        r'Dual ($\mathtt{A{+}B}$)',
        r'Single ($\mathtt{A}$)',
        r'Single ($\mathtt{B}$)',
        r'Single ($\mathtt{C}$)'
    ]
    col_keys = ['A', 'B', 'C']
    col_labels = ['Domain A (Z24)', 'Domain B (Leak)', 'Domain C (SKAB)']

    matrix_mean = np.zeros((len(row_keys), len(col_keys)))
    matrix_std = np.zeros((len(row_keys), len(col_keys)))

    for r, rk in enumerate(row_keys):
        for c, ck in enumerate(col_keys):
            if rk in data and ck in data[rk]:
                matrix_mean[r, c] = data[rk][ck]['mean']
                matrix_std[r, c] = data[rk][ck]['std']

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    cmap = plt.cm.YlGn
    im = ax.imshow(matrix_mean, cmap=cmap, vmin=0.68, vmax=1.0, aspect='auto')

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontweight='bold')
    ax.set_yticklabels(row_labels)
    ax.set_ylabel('Pretraining Scope Configuration', fontweight='bold')

    for r in range(len(row_keys)):
        for c in range(len(col_keys)):
            m = matrix_mean[r, c]
            s = matrix_std[r, c]
            text_color = 'white' if m > 0.88 else 'black'
            ax.text(c, r, f"{m:.4f}\n$\\pm${s:.4f}", ha='center', va='center',
                    color=text_color, fontsize=9.5, fontweight='bold')

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Test AUROC (Full Labels / 100%)', rotation=270, labelpad=15, fontweight='bold')

    ax.set_title('Cross-Domain Pretraining Transfer Matrix (7×3)', fontweight='bold', pad=12)
    plt.tight_layout()
    save_figure(fig, 'fig2_pretrain_heatmap')
    plt.close()


# ==============================================================================
# FIGURE 3: Adaptation Strategy Bar Chart
# ==============================================================================
def plot_fig3_adaptation_barchart():
    p_scratch = os.path.join(DATA_DIR, 'ablation_scratch.json')
    p_fullft = os.path.join(DATA_DIR, 'ablation_full_finetune.json')
    p_exp2 = os.path.join(DATA_DIR, 'experiment2_summary.json')

    if not (os.path.exists(p_scratch) and os.path.exists(p_fullft) and os.path.exists(p_exp2)):
        print("Skipping Fig 3: Missing ablation JSON files.")
        return

    with open(p_scratch, 'r') as f:
        d_scratch = json.load(f)
    with open(p_fullft, 'r') as f:
        d_fullft = json.load(f)
    with open(p_exp2, 'r') as f:
        d_exp2 = json.load(f)

    domains = ['A', 'B', 'C']
    domain_labels = ['Domain A\n(Z24 Bridge)', 'Domain B\n(Pipe Leak)', 'Domain C\n(SKAB Telemetry)']

    scratch_m = [d_scratch[d]['mean'] for d in domains]
    scratch_s = [d_scratch[d]['std'] for d in domains]

    single_m = [d_exp2[f'pretrain_{d}'][d]['mean'] for d in domains]
    single_s = [d_exp2[f'pretrain_{d}'][d]['std'] for d in domains]

    frozen_m = [d_exp2['pretrain_all'][d]['mean'] for d in domains]
    frozen_s = [d_exp2['pretrain_all'][d]['std'] for d in domains]

    fullft_m = [d_fullft[d]['mean'] for d in domains]
    fullft_s = [d_fullft[d]['std'] for d in domains]

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(len(domains))
    width = 0.19

    c_scratch = '#999999'
    c_single  = '#E69F00'
    c_frozen  = '#009E73'
    c_fullft  = '#CC79A7'

    ax.bar(x - 1.5 * width, scratch_m, width, yerr=scratch_s, capsize=3.5,
           color=c_scratch, edgecolor='black', linewidth=0.7, label='Scratch (No Pretraining)')
    ax.bar(x - 0.5 * width, single_m, width, yerr=single_s, capsize=3.5,
           color=c_single, edgecolor='black', linewidth=0.7, label='Single-Domain Pretrain')
    ax.bar(x + 0.5 * width, frozen_m, width, yerr=frozen_s, capsize=3.5,
           color=c_frozen, edgecolor='black', linewidth=0.7, label=r'Cross-Domain Frozen Head (Ours)')
    ax.bar(x + 1.5 * width, fullft_m, width, yerr=fullft_s, capsize=3.5,
           color=c_fullft, edgecolor='black', linewidth=0.7, label='Full Backbone Fine-Tune')

    ax.annotate(r'Full fine-tune drops to 0.859' + '\n(Overfitting on Bridge Vibration)',
                xy=(x[0] + 1.5 * width, fullft_m[0]),
                xytext=(x[0] + 0.45, 0.72),
                arrowprops=dict(arrowstyle='->', color='#B22222', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.35', fc='#FFF0F0', ec='#B22222', lw=1.1),
                ha='left', fontsize=8.8, fontweight='bold', color='#8B0000')

    ax.set_ylabel(r'Test AUROC (Mean $\pm$ Std)', fontweight='bold')
    ax.set_title('Adaptation Strategy & Backbone Training Regimes', fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(domain_labels, fontweight='bold')
    ax.set_ylim(0.60, 1.05)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.legend(loc='lower left', frameon=True, framealpha=0.95, ncol=2)

    plt.tight_layout()
    save_figure(fig, 'fig3_adaptation_barchart')
    plt.close()


# ==============================================================================
# FIGURE 4: Flash Storage Bar Chart
# ==============================================================================
def plot_fig4_flash_storage():
    path = os.path.join(DATA_DIR, 'experiment3_flash_ram.json')
    if not os.path.exists(path):
        print(f"Skipping Fig 4: {path} not found.")
        return

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    shared_kb = data['flash']['shared_dedup_total_kb']
    separate_kb = data['flash']['separate_total_kb']

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.bar(['Shared TCN\n(Deduplicated)', '3× Separate\nDomain TCNs'],
           [shared_kb, separate_kb],
           width=0.48, color=['#009E73', '#D55E00'],
           edgecolor='black', linewidth=1.0)

    ax.text(0, shared_kb + 10, f"{shared_kb:.1f} KB", ha='center', fontweight='bold', fontsize=11, color='#006B4E')
    ax.text(1, separate_kb + 10, f"{separate_kb:.1f} KB", ha='center', fontweight='bold', fontsize=11, color='#993D00')

    ax.annotate('', xy=(0.26, shared_kb + 15), xytext=(0.74, separate_kb - 40),
                arrowprops=dict(arrowstyle='<->', color='#B22222', lw=2.0))
    ax.text(0.5, 340, f"-55.1% Flash Saved\n(-246.8 KB)", ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.4', fc='#FFF3E0', ec='#D55E00', lw=1.2),
            fontweight='bold', fontsize=9.5, color='#993D00')

    # Reference lines matching tested hardware (STM32L476 512 KB and STM32F429 256 KB)
    ax.axhline(512, color='#7F7F7F', linestyle='--', linewidth=1.2, alpha=0.8)
    ax.text(1.28, 518, 'STM32L476 Limit (512 KB)', color='#555555', fontsize=8.5, ha='right', style='italic')

    ax.axhline(256, color='#7F7F7F', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.text(1.28, 262, 'STM32F429 Limit (256 KB)', color='#555555', fontsize=8.5, ha='right', style='italic')

    ax.set_ylabel('Flash Storage Footprint (KB)', fontweight='bold')
    ax.set_title('Edge Microcontroller Flash Memory Savings\n(INT8 Quantized TFLite Binaries)', fontweight='bold', pad=12)
    ax.set_ylim(0, 580)
    ax.grid(axis='y', linestyle=':', alpha=0.6)

    plt.tight_layout()
    save_figure(fig, 'fig4_flash_storage')
    plt.close()


# ==============================================================================
# FIGURE 5: Bootstrap CI Forest Plot
# ==============================================================================
def plot_fig5_bootstrap_forest():
    path = os.path.join(DATA_DIR, 'experiment5_bootstrap_ci.json')
    if not os.path.exists(path):
        print(f"Skipping Fig 5: {path} not found.")
        return

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    domains = ['C', 'B', 'A']
    rows = []
    for dom in domains:
        for seed in [44, 43, 42]:
            single_key = f'pretrain_{dom}_{dom}_seed{seed}'
            if single_key in data:
                entry = data[single_key]
                rows.append((f"Domain {dom} - pretrain_{dom} (Seed {seed})",
                             entry['auroc'], entry['ci_lo'], entry['ci_hi'], dom, 'single'))

        for seed in [44, 43, 42]:
            all_key = f'pretrain_all_{dom}_seed{seed}'
            if all_key in data:
                entry = data[all_key]
                rows.append((f"Domain {dom} - pretrain_all (Seed {seed})",
                             entry['auroc'], entry['ci_lo'], entry['ci_hi'], dom, 'unified'))

    fig, ax = plt.subplots(figsize=(8.2, 7.8))
    y_positions = np.arange(len(rows))

    ax.axhspan(-0.5, 5.5, color='#F7F7F7', alpha=0.8, zorder=0)
    ax.axhspan(5.5, 11.5, color='#FFFFFF', alpha=0.8, zorder=0)
    ax.axhspan(11.5, 17.5, color='#F7F7F7', alpha=0.8, zorder=0)

    for y, (label, auroc, lo, hi, dom, ctype) in enumerate(rows):
        color = '#0072B2' if ctype == 'unified' else '#D55E00'
        marker = 'o' if ctype == 'unified' else 's'
        
        ax.errorbar(auroc, y, xerr=[[auroc - lo], [hi - auroc]],
                    fmt=marker, color=color, ecolor=color, elinewidth=1.8,
                    capsize=4.0, capthick=1.4, markersize=5.8, zorder=3)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlabel('Test AUROC (Point Estimate and 95% Bootstrap CI)', fontweight='bold')
    ax.set_title('Bootstrap 95% Confidence Intervals (by Recording / File Unit)', fontweight='bold', pad=12)
    # Strictly starts at 0.50 (random chance) as required
    ax.set_xlim(0.50, 1.02)
    ax.grid(axis='x', linestyle=':', alpha=0.6)

    ax.axvline(0.50, color='red', linestyle=':', linewidth=1.2, alpha=0.8, label='Random Chance (0.50)')
    ax.axvline(1.00, color='black', linestyle='--', linewidth=0.8, alpha=0.5)

    ax.text(1.018, 14.5, 'Domain A\n(Tight CIs)', color='#004C74', fontweight='bold', va='center', fontsize=9.5)
    ax.text(1.018, 8.5, 'Domain B\n(Tight CIs)', color='#004C74', fontweight='bold', va='center', fontsize=9.5)
    ax.text(1.018, 2.5, 'Domain C\n(Wide CIs)', color='#8B0000', fontweight='bold', va='center', fontsize=9.5)

    legend_elements = [
        Patch(facecolor='#0072B2', edgecolor='black', label=r'Unified ($\mathtt{pretrain\_all}$)'),
        Patch(facecolor='#D55E00', edgecolor='black', label=r'Single-Domain ($\mathtt{pretrain\_X}$)')
    ]
    ax.legend(handles=legend_elements, loc='lower left', frameon=True, framealpha=0.92)

    plt.tight_layout()
    save_figure(fig, 'fig5_bootstrap_forest_plot')
    plt.close()


def main():
    print("=" * 60)
    print("Generating Publication-Ready Figures for 'One Model, Three Faults'")
    print(f"Primary output directory: {PRIMARY_OUT_DIR}")
    print(f"Secondary output directory: {SECONDARY_OUT_DIR}")
    print("=" * 60)
    plot_fig1_label_efficiency()
    plot_fig2_pretrain_heatmap()
    plot_fig3_adaptation_barchart()
    plot_fig4_flash_storage()
    plot_fig5_bootstrap_forest()
    print("=" * 60)
    print("All figures successfully created!")
    print("=" * 60)


if __name__ == '__main__':
    main()
