"""
Stage 1 completion gate.
Checks that all expected outputs exist and that smoke-test AUROCs are plausible.
Must PASS before Stage 2 begins.
"""
import argparse
import json
import os
import sys

REQUIRED_FILES = [
    'outputs/domain_A_train_normal.npz',
    'outputs/domain_A_val_normal.npz',
    'outputs/domain_A_val_fault.npz',
    'outputs/domain_A_test_normal.npz',
    'outputs/domain_A_test_fault.npz',
    'outputs/domain_A_finetune_fault.npz',
    'outputs/domain_B_train.npz',
    'outputs/domain_B_val.npz',
    'outputs/domain_B_test.npz',
    'outputs/domain_B_test_byunit.npz',
    'outputs/domain_C_train_normal.npz',
    'outputs/domain_C_finetune_fault.npz',
    'outputs/domain_C_val.npz',
    'outputs/domain_C_test.npz',
    'outputs/domain_C_test_byunit.npz',
    'outputs/model_param_counts.txt',
    'outputs/model_param_counts.env',
    'outputs/finetune_results.json',
]

BASE_CONFIGS = [
    'pretrain_all', 'pretrain_BC', 'pretrain_AC', 'pretrain_AB',
    'pretrain_A', 'pretrain_B', 'pretrain_C'
]


def check(norm='group'):
    failures = []

    for f in REQUIRED_FILES:
        if not os.path.exists(f):
            failures.append(f"MISSING FILE: {f}")

    # Check checkpoints (support both standard and _bn)
    suffix = '_bn' if norm == 'batch' else ''
    for cfg in BASE_CONFIGS:
        ckpt_candidate = f'outputs/checkpoints/{cfg}/seed42{suffix}.pt'
        alt_candidate = f'outputs/checkpoints/{cfg}/seed42.pt'
        if not os.path.exists(ckpt_candidate) and not os.path.exists(alt_candidate):
            failures.append(f"MISSING CHECKPOINT: {ckpt_candidate} (or {alt_candidate})")

    if failures:
        print("STAGE 1 GATE: FAILED")
        for msg in failures:
            print(f"  {msg}")
        sys.exit(1)

    # Check at least one AUROC > 0.5 in finetune results
    with open('outputs/finetune_results.json', 'r', encoding='utf-8') as f:
        results = json.load(f)

    if not results:
        failures.append("finetune_results.json is empty")
    else:
        valid_aurocs = [r['auroc'] for r in results if r.get('auroc') is not None and r['auroc'] == r['auroc']]
        if not valid_aurocs:
            failures.append("No valid AUROC values found in finetune_results.json")
        elif max(valid_aurocs) < 0.5:
            failures.append(f"All AUROCs below 0.5 (max={max(valid_aurocs):.4f}) - check pipeline")

    if failures:
        print("STAGE 1 GATE: FAILED")
        for msg in failures:
            print(f"  {msg}")
        sys.exit(1)

    # Write gate file
    valid_aurocs = [r['auroc'] for r in results if r.get('auroc') is not None and r['auroc'] == r['auroc']]
    with open('outputs/stage1_gate.txt', 'w', encoding='utf-8') as f:
        f.write("PASS\n")
        f.write(f"Results checked: {len(results)}\n")
        f.write(f"AUROC range: {min(valid_aurocs):.4f}-{max(valid_aurocs):.4f}\n")

    print("STAGE 1 GATE: PASS -> outputs/stage1_gate.txt written")
    print(f"  {len(results)} fine-tune results, AUROC range "
          f"{min(valid_aurocs):.4f}-{max(valid_aurocs):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--norm', default='group', choices=['group', 'batch'])
    args = parser.parse_args()
    check(norm=args.norm)


if __name__ == '__main__':
    main()
