"""
Generate 3 separate standalone figures for the Label Efficiency Curves:
  1. fig1a_domain_A_label_efficiency.png (Domain A: Z24 Bridge Vibration)
  2. fig1b_domain_B_label_efficiency.png (Domain B: Pipe Leak Acoustics)
  3. fig1c_domain_C_label_efficiency.png (Domain C: SKAB Telemetry)

Also generates aliases:
  - fig1_domain_A.png
  - fig1_domain_B.png
  - fig1_domain_C.png

PNG format only, 300 DPI, no PDF files generated.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10.5,
    'ytick.labelsize': 10.5,
    'legend.fontsize': 10.5,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

PRIMARY_OUT_DIR = os.path.join(BASE_DIR, 'figures')
SECONDARY_OUT_DIR = os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs', 'figures')

os.makedirs(PRIMARY_OUT_DIR, exist_ok=True)
os.makedirs(SECONDARY_OUT_DIR, exist_ok=True)

# Find data source
if os.path.exists(os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs', 'experiment1_summary.json')):
    DATA_PATH = os.path.join(BASE_DIR, 'one_model_three_faults_results', 'outputs', 'experiment1_summary.json')
else:
    DATA_PATH = os.path.join(BASE_DIR, 'outputs', 'experiment1_summary.json')


def plot_separate_domain_graphs():
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    domains = ['A', 'B', 'C']
    domain_titles = {
        'A': 'Domain A: Z24 Bridge Vibration',
        'B': 'Domain B: Pipe Leak Acoustics',
        'C': 'Domain C: SKAB Telemetry'
    }
    y_limits = {
        'A': (0.65, 1.01),
        'B': (0.65, 1.01),
        'C': (0.55, 0.88)
    }

    color_unified = '#0072B2'
    color_single  = '#D55E00'

    for dom in domains:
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

        # Standalone square-to-wide figure for single plot
        fig, ax = plt.subplots(figsize=(6.2, 5.0))

        # 1. Unified line
        ax.plot(fracs_all, means_all, marker='o', markersize=6.5, color=color_unified, linewidth=2.4,
                label=r'Unified ($\mathtt{pretrain\_all}$)')
        ax.fill_between(fracs_all, means_all - stds_all, means_all + stds_all,
                        color=color_unified, alpha=0.18)

        # 2. Single-Domain line
        ax.plot(fracs_s, means_s, marker='s', markersize=6.5, linestyle='--', color=color_single, linewidth=2.2,
                label=rf'Single-Domain ($\mathtt{{{single_key}}}$)')
        ax.fill_between(fracs_s, means_s - stds_s, means_s + stds_s,
                        color=color_single, alpha=0.18)

        ax.set_title(domain_titles[dom], fontweight='bold', pad=12)
        ax.set_xlabel('Supervision / Labeled Fraction (%)', fontweight='bold', labelpad=8)
        ax.set_ylabel(r'Test AUROC (Mean $\pm$ 1 Std)', fontweight='bold', labelpad=8)
        
        ax.set_xscale('log')
        ax.set_xticks([2, 5, 10, 25, 50, 100])
        ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
        ax.set_ylim(y_limits[dom])
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#CCCCCC')

        # Domain B callout
        if dom == 'B':
            ax.annotate('+3.92% Gap\n(0.962 vs 0.923)',
                        xy=(10, 0.9622), xytext=(8.5, 0.81),
                        arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.8),
                        bbox=dict(boxstyle='round,pad=0.45', fc='#E8F4F8', ec='#0072B2', lw=1.3),
                        ha='center', fontsize=9.5, fontweight='bold', color='#004C74')

        plt.tight_layout()

        # Save only PNG files (NO PDF)
        filenames = [
            f"fig1_{dom.lower()}_label_efficiency.png",
            f"fig1_domain_{dom}.png",
            f"fig1{dom.lower()}_label_efficiency_domain_{dom}.png"
        ]

        for target_dir in [PRIMARY_OUT_DIR, SECONDARY_OUT_DIR]:
            for fname in filenames:
                save_path = os.path.join(target_dir, fname)
                fig.savefig(save_path, format='png', dpi=300)

        plt.close(fig)
        print(f"Generated standalone graph for Domain {dom} -> {os.path.join(PRIMARY_OUT_DIR, filenames[0])}")

    # Remove any stray .pdf files in figures directories if they exist
    for target_dir in [PRIMARY_OUT_DIR, SECONDARY_OUT_DIR]:
        for f in os.listdir(target_dir):
            if f.endswith('.pdf'):
                os.remove(os.path.join(target_dir, f))
                print(f"Removed pdf: {f}")


if __name__ == '__main__':
    print("=" * 60)
    print("Generating 3 Separate Graphs for Label Efficiency (PNG only)")
    print("=" * 60)
    plot_separate_domain_graphs()
    print("=" * 60)
    print("All 3 separate domain graphs successfully generated!")
    print("=" * 60)
