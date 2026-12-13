# One Model, Three Faults

Cross-domain fault detection with a single shared TCN backbone across three modalities:

- **Domain A:** Z24 Bridge vibration (SHM)
- **Domain B:** Water pipe leak acoustics
- **Domain C:** SKAB industrial telemetry

The shared backbone (104,000 parameters) plus three domain stems and heads (171,075 parameters in total) deploys as one INT8 TFLite binary of about 201 KB. Three separate models need about 447.8 KB, so sharing saves 55.1% of flash.

## Key Results (mean AUROC, 3 seeds, 100% labels)

| Method | Domain A | Domain B | Domain C |
|---|---|---|---|
| Isolation Forest | 0.561 | 0.848 | 0.550 |
| One-Class SVM | 0.623 | 0.886 | 0.502 |
| MOMENT-1-large (zero-shot) | 0.700 | 0.520 | 0.689 |
| Scratch (no pretraining) | 0.969 | 0.989 | 0.686 |
| Single-domain pretrain | 0.965 | 0.973 | 0.749 |
| **Shared pretrain (`pretrain_all`)** | **0.983** | 0.988 | 0.709 |

Pretraining helps most when labels are scarce. For example, on Domain B with 10% labels, `pretrain_all` reaches 0.962 against 0.923 for single-domain pretraining. Domain C has wide bootstrap confidence intervals because SKAB has few scenarios.

Full tables are in `outputs/final_results_table.txt`. Plots are in `figures/`.

## Repository Layout

```text
.
├── 00_setup_envs.sh ... 04_run_stage2.sh   # Pipeline stages
├── run_all.sh / run_smoke.sh               # Full run / quick smoke test
├── package_results.sh                      # Archive deliverables
├── scripts/                                # Python modules (model, preprocessing, training, experiments, figures)
├── outputs/                                # Result JSONs, final table, INT8 .tflite binaries
├── figures/                                # Publication figures (PNG)
└── requirements.txt
```

Raw datasets, checkpoints, intermediate `.npz` files and manuscript drafts are not tracked (see `.gitignore`).

## Reproducing

```bash
bash 00_setup_envs.sh          # venvs: main, tflite, foundation
bash 01_download_datasets.sh   # SKAB auto; Z24 and Leak per printed instructions
bash 02_run_preprocessing.sh
bash run_smoke.sh              # quick check (~10 min)
bash run_all.sh                # full pipeline
python scripts/generate_paper_figures.py
python scripts/generate_separate_graphs.py
```

Extra experiments: `scripts/run_classical_baselines.py` (IF, OC-SVM), `scripts/ablation_scratch.py`, `scripts/ablation_full_finetune.py`.

## Datasets

- Z24 Bridge: https://zenodo.org/record/3745914
- Water pipe acoustics: https://data.mendeley.com/datasets/p6kk6ryk7d and Zenodo record 18631450
- SKAB: https://github.com/waico/SKAB

## Hardware

Training was run on an NVIDIA RTX 6000 Ada (48 GB). Target MCUs for the RAM and flash analysis: STM32H743, STM32L476, STM32F429.
