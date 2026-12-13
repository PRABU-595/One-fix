"""
Orchestrates TFLite INT8 conversion for Shared and Separate models across domains A, B, C.
Invoked inside venv_tflite by experiment3.py.
"""
import glob
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tflite_ops import convert_to_int8_tflite, verify_int8, get_tflite_file_size_kb


def find_checkpoint(pretrain_cfg, domain):
    # Try fully fine-tuned checkpoint first
    patterns = [
        f'outputs/checkpoints/finetune_{pretrain_cfg}_{domain}_frac1.00_seed42*.pt',
        f'outputs/checkpoints/finetune_{pretrain_cfg}_{domain}_frac0.10_seed42*.pt',
        f'outputs/checkpoints/{pretrain_cfg}/seed42*.pt',
    ]
    for p in patterns:
        matches = sorted(glob.glob(p))
        if matches:
            return matches[0]
    return None


def load_rep_data(domain):
    if domain == 'A':
        path = 'outputs/domain_A_train_normal.npz'
    elif domain == 'B':
        path = 'outputs/domain_B_train.npz'
    elif domain == 'C':
        path = 'outputs/domain_C_train_normal.npz'
    else:
        raise ValueError(f"Unknown domain: {domain}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}")
    d = np.load(path, allow_pickle=True)
    X = d['X']
    if domain == 'B' and 'y' in d:
        X = X[d['y'] == 0]
    return X[:min(200, len(X))].astype(np.float32)


def main():
    tflite_dir = 'outputs/tflite'
    os.makedirs(tflite_dir, exist_ok=True)
    domains = ['A', 'B', 'C']

    for domain in domains:
        print(f"\n==================== Converting Domain {domain} ====================")
        rep_data = load_rep_data(domain)
        input_shape = rep_data.shape[1:]

        # Shared model
        shared_ckpt = find_checkpoint('pretrain_all', domain)
        shared_out = f'{tflite_dir}/shared_{domain}.tflite'
        if shared_ckpt:
            print(f"Found shared checkpoint: {shared_ckpt}")
            res = convert_to_int8_tflite(shared_ckpt, domain, shared_out, rep_data, input_shape)
            if res and os.path.exists(shared_out):
                verify_int8(shared_out)
                size_kb = get_tflite_file_size_kb(shared_out)
                print(f"Shared {domain} TFLite size: {size_kb:.2f} KB")
        else:
            print(f"Warning: shared checkpoint for Domain {domain} not found.")

        # Separate model
        sep_ckpt = find_checkpoint(f'pretrain_{domain}', domain)
        sep_out = f'{tflite_dir}/separate_{domain}.tflite'
        if sep_ckpt:
            print(f"Found separate checkpoint: {sep_ckpt}")
            res = convert_to_int8_tflite(sep_ckpt, domain, sep_out, rep_data, input_shape)
            if res and os.path.exists(sep_out):
                verify_int8(sep_out)
                size_kb = get_tflite_file_size_kb(sep_out)
                print(f"Separate {domain} TFLite size: {size_kb:.2f} KB")
        else:
            print(f"Warning: separate checkpoint for Domain {domain} not found.")

    print("\nTFLite conversion orchestration finished.")


if __name__ == '__main__':
    main()
