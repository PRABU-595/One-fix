# One Model, Three Faults: End-to-End Pipeline

Cross-domain multi-task fault detection across civil infrastructure (Z24 Bridge vibration), municipal water distribution (water pipe acoustics), and industrial process telemetry (SKAB).

---

## Hardware & Target System Specifications
- **GPU:** NVIDIA RTX 6000 Ada Generation (48 GB VRAM, CUDA 12.x)
- **Target OS:** Ubuntu 22.04 LTS
- **Architecture:** PyTorch 2.x + CUDA 12.1, INT8 TFLite Edge Runtime, MOMENT Foundation Model

---

## Directory Structure

```text
one_model_three_faults/
├── README.md
├── 00_setup_envs.sh          # Sets up venv_main, venv_tflite, venv_foundation
├── 01_download_datasets.sh   # Downloads and verifies Domains A, B, and C
├── 02_run_preprocessing.sh   # Runs preprocessing for all 3 domains
├── 03_run_stage1.sh          # Runs model verification, pretrain, finetune, gate
├── 04_run_stage2.sh          # Runs experiments 1, 2, 3, 4, 5 & builds final table
├── run_smoke.sh              # 10-minute smoke test
├── run_all.sh                # End-to-end full execution
├── package_results.sh        # Packages all deliverables into all_results.tar.gz
├── data/
│   ├── domain_A/             # Z24 Bridge KW43 mat files
│   ├── domain_B/             # Water pipe acoustic wav files (normal/, leak/)
│   └── domain_C/             # SKAB repository (git cloned)
├── outputs/
│   ├── checkpoints/          # Pretrained & fine-tuned checkpoints
│   ├── tflite/               # Quantized INT8 .tflite models
│   └── ...                   # Tables, JSON summaries, and plots
└── scripts/
    ├── utils.py              # parse_env() and bootstrap_auroc_ci()
    ├── model.py              # MultiDomainModel, TCN backbone, param counting
    ├── preprocess_A.py       # Z24 Bridge STFT processing
    ├── preprocess_B.py       # Mendeley pipe acoustic STFT processing
    ├── preprocess_C.py       # SKAB telemetry windowing & z-score
    ├── pretrain.py           # Phase 1: 7 autoencoder pretraining configs x seeds
    ├── finetune.py           # Phase 2: Supervised fine-tuning across label fracs
    ├── stage1_gate.py        # Validation gate (must PASS before Stage 2)
    ├── experiment1.py        # H1 & H2: Label efficiency evaluation & plot
    ├── experiment2.py        # H1 ablation heatmap
    ├── experiment3.py        # H3: Flash savings (step 9g fix) & MCU RAM fit
    ├── run_tflite_conversion.py # Subprocess INT8 conversion orchestrator
    ├── tflite_ops.py         # 3-converter fallback chain & INT8 verification
    ├── experiment4.py        # H4 & H5: MOMENT foundation model comparisons
    ├── experiment5.py        # Bootstrap 95% CIs by recording/file unit
    └── build_final_table.py  # Aggregates all deliverables into final table
```

---

## Quick Start on the GPU Server

### 1. Extract Archive on the Server
```bash
unzip one_model_three_faults.zip
cd one_model_three_faults
chmod +x *.sh
```

### 2. Setup Isolated Virtual Environments
Creates `venv_main`, `venv_tflite`, and `venv_foundation`:
```bash
bash 00_setup_envs.sh
```

### 3. Prepare Datasets
```bash
bash 01_download_datasets.sh
```
- **Domain A (Z24 Bridge):** Download the KW43 `.mat` files from [Zenodo (3745914)](https://zenodo.org/record/3745914) into `data/domain_A/`.
- **Domain B (Water Pipe Acoustics):** Download from [Mendeley Data](https://data.mendeley.com/datasets/p6kk6ryk7d) into `data/domain_B/normal/` and `data/domain_B/leak/`.
- **Domain C (SKAB Telemetry):** Automatically cloned by `01_download_datasets.sh` into `data/domain_C/SKAB`.

### 4. Run Preprocessing
Generates all spectrograms, windowed telemetry, and test splits:
```bash
bash 02_run_preprocessing.sh
```

### 5. Run Smoke Test (< 10 Minutes)
Verifies the complete pipeline end-to-end on 1 seed with 3 epochs:
```bash
bash run_smoke.sh
```
Expected output:
- `outputs/stage1_gate.txt`: `PASS`
- `outputs/model_param_counts.env`: Machine-readable key=value format
- `outputs/final_results_table.txt`: Populated with smoke AUROC scores

### 6. Run Full Training & All Experiments
Runs all 7 pretraining configurations across 3 seeds (100 epochs), 6 label fractions, all 5 experiments, and compiles the final report:
```bash
bash run_all.sh
```

---

## GroupNorm Consistency Rule (Rule 7)
If INT8 TFLite conversion fails due to GroupNorm compatibility on edge runtimes:
```bash
# Re-run pretraining and fine-tuning with BatchNorm:
bash 03_run_stage1.sh --norm batch

# Run downstream experiments using the _bn checkpoints:
bash 04_run_stage2.sh
```

---

## Deliverables Checklist
All outputs land in `outputs/` and are packaged into `outputs/all_results.tar.gz`:
- `outputs/final_results_table.txt`
- `outputs/experiment1_label_efficiency.png`
- `outputs/experiment1_summary.json`
- `outputs/experiment2_ablation_heatmap.png`
- `outputs/experiment2_summary.json`
- `outputs/experiment3_flash_ram.json`
- `outputs/experiment4_foundation_results.json`
- `outputs/experiment5_bootstrap_ci.json`
- `outputs/model_param_counts.txt`
- `outputs/model_param_counts.env`
- `outputs/finetune_results.json`
- `outputs/stage1_gate.txt`
