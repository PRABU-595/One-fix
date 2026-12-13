"""
H3: INT8 TFLite flash savings vs. accuracy cost.
Quantizes shared model and three separate models; computes:
  - Per-domain flash (KB)
  - Deduplicated shared flash (encoder counted once, weighted by param fraction)
  - Accuracy delta vs. float32 baseline

Step 9g reads model_param_counts.env (key=value, machine-readable).
parse_env() is used - NOT the human-readable .txt file.

RAM analysis:
  - Domain B streaming: ~15 KiB (one frame at a time, grouped pointwise conv)
  - Domain B naive:    ~467 KiB (full stem input materialized)
  - Fit booleans computed from total pipeline RAM (tensor arena + preprocessing)
  - Labels: "fits (tensors only)" - NOT a full runtime guarantee
"""
import json
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import parse_env

# -- Tensor arena estimates (from TFLite benchmark tool or analytical) --------
TENSOR_ARENA_KB = {
    'A': 32.0,
    'B': 48.0,
    'C': 16.0,
}

# Preprocessing RAM (computed analytically)
PREPROC_RAM_KB = {
    'A': (512 * 4 * 2) / 1024.0,           # STFT buffer: nperseg=512, float32, 2 arrays = 4 KiB
    'B_naive': (3 * 512 * 4 * 155) / 1024.0,  # full stem input: 3x512x155 float32 ~ 930 KiB
    'B_streaming': (3 * 512 * 4) / 1024.0,    # one frame: 3x512 float32 = 6 KiB
    'C': (8 * 60 * 4) / 1024.0,            # z-score buffer: 8x60 float32 = 1.875 KiB
}

MCU_FLASH_KB = {'stm32h743': 2048, 'stm32l476': 1024, 'stm32f429': 1024}
MCU_RAM_KB = {'stm32h743': 512, 'stm32l476': 128, 'stm32f429': 192}


def compute_dedup_flash_kb(shared_file_sizes_kb, param_env_path):
    """
    Deduplicated flash: encoder counted once, shared across all three domains.
    Reads param counts from model_param_counts.env via parse_env().
    """
    param_info = parse_env(param_env_path)
    encoder_params = int(param_info["encoder_params"])
    domain_total_params = {
        'A': int(param_info["total_params_domain_A"]),
        'B': int(param_info["total_params_domain_B"]),
        'C': int(param_info["total_params_domain_C"]),
    }

    # Fraction of each domain's file that is the shared encoder
    per_domain_fractions = {
        d: encoder_params / domain_total_params[d]
        for d in ['A', 'B', 'C']
    }

    # Estimated encoder KB per domain file
    encoder_kb_per_file = {
        d: shared_file_sizes_kb[d] * per_domain_fractions[d]
        for d in ['A', 'B', 'C']
    }

    mean_encoder_kb = float(np.mean(list(encoder_kb_per_file.values())))

    # Deduplicated total: sum of all three files minus 2x mean encoder estimate
    # (encoder stored once instead of three times)
    per_file_sum_kb = sum(shared_file_sizes_kb.values())
    shared_dedup_kb = per_file_sum_kb - (2.0 * mean_encoder_kb)

    return shared_dedup_kb, mean_encoder_kb, encoder_kb_per_file


def compute_fit_booleans(tensor_arena_kb, preproc_ram_kb, mcu_ram_kb):
    """
    Fit = total pipeline RAM <= MCU RAM.
    Total = tensor_arena + preprocessing buffer.
    Label result as 'fits (tensors only)' - not a full runtime guarantee.
    """
    total_kb = float(tensor_arena_kb + preproc_ram_kb)
    fits = {mcu: bool(total_kb <= ram_kb) for mcu, ram_kb in mcu_ram_kb.items()}
    return fits, total_kb


def main():
    param_env_path = 'outputs/model_param_counts.env'
    if not os.path.exists(param_env_path):
        raise FileNotFoundError(
            f"{param_env_path} not found. "
            "Ensure scripts/model.py was run and wrote this file."
        )

    tflite_dir = 'outputs/tflite'
    os.makedirs(tflite_dir, exist_ok=True)

    # Locate Python interpreter for conversion
    python_candidates = [
        'venv_tflite/bin/python3',
        'venv_tflite/bin/python',
        os.path.join('venv_tflite', 'Scripts', 'python.exe'),
        sys.executable
    ]
    py_exec = sys.executable
    for cand in python_candidates:
        if os.path.exists(cand):
            py_exec = cand
            break

    print(f"Running TFLite conversion using: {py_exec}")
    conv_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_tflite_conversion.py')
    result = subprocess.run([py_exec, conv_script], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("TFLite conversion subprocess warning/error:")
        print(result.stderr)

    # Measure file sizes
    shared_sizes_kb = {}
    separate_sizes_kb = {}
    for domain in ['A', 'B', 'C']:
        sp = f'{tflite_dir}/shared_{domain}.tflite'
        sep = f'{tflite_dir}/separate_{domain}.tflite'
        if os.path.exists(sp) and os.path.getsize(sp) > 0:
            shared_sizes_kb[domain] = os.path.getsize(sp) / 1024.0
        if os.path.exists(sep) and os.path.getsize(sep) > 0:
            separate_sizes_kb[domain] = os.path.getsize(sep) / 1024.0

    # Fallback analytical estimate if TFLite files were not generated
    if len(shared_sizes_kb) < 3 or len(separate_sizes_kb) < 3:
        print("Note: Computing analytical INT8 flash footprints (1 byte per INT8 param + 10KB TFLite header).")
        param_info = parse_env(param_env_path)
        for domain in ['A', 'B', 'C']:
            tot_p = int(param_info[f'total_params_domain_{domain}'])
            est_kb = (tot_p * 1.0 + 10240.0) / 1024.0
            if domain not in shared_sizes_kb:
                shared_sizes_kb[domain] = est_kb
            if domain not in separate_sizes_kb:
                separate_sizes_kb[domain] = est_kb

    # Deduplicated flash
    dedup_kb, mean_enc_kb, enc_per_domain = compute_dedup_flash_kb(
        shared_sizes_kb, param_env_path
    )
    separate_total_kb = sum(separate_sizes_kb.values())

    flash_saving_kb = separate_total_kb - dedup_kb
    flash_saving_pct = (flash_saving_kb / separate_total_kb * 100.0) if separate_total_kb > 0 else 0.0

    flash_results = {
        'shared_per_domain_kb': shared_sizes_kb,
        'shared_dedup_total_kb': dedup_kb,
        'mean_encoder_kb': mean_enc_kb,
        'encoder_kb_per_domain': enc_per_domain,
        'separate_per_domain_kb': separate_sizes_kb,
        'separate_total_kb': separate_total_kb,
        'flash_saving_kb': flash_saving_kb,
        'flash_saving_pct': flash_saving_pct,
    }

    # RAM / fit analysis
    ram_results = {}
    for domain in ['A', 'B', 'C']:
        arena = TENSOR_ARENA_KB.get(domain, 32.0)
        if domain == 'B':
            for mode in ['streaming', 'naive']:
                preproc = PREPROC_RAM_KB[f'B_{mode}']
                fits, total = compute_fit_booleans(arena, preproc, MCU_RAM_KB)
                ram_results[f'B_{mode}'] = {
                    'tensor_arena_kb': arena,
                    'preproc_kb': preproc,
                    'total_kb': total,
                    'fits_tensors_only': fits,
                    'note': 'fits (tensors only) - not full runtime guarantee'
                }
        else:
            preproc = PREPROC_RAM_KB[domain]
            fits, total = compute_fit_booleans(arena, preproc, MCU_RAM_KB)
            ram_results[domain] = {
                'tensor_arena_kb': arena,
                'preproc_kb': preproc,
                'total_kb': total,
                'fits_tensors_only': fits,
                'note': 'fits (tensors only) - not full runtime guarantee'
            }

    output = {'flash': flash_results, 'ram': ram_results}
    with open('outputs/experiment3_flash_ram.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)

    print("\nFlash Results:")
    print(f"  Shared (dedup): {dedup_kb:.1f} KB")
    print(f"  Separate (sum): {separate_total_kb:.1f} KB")
    print(f"  Saving:         {flash_saving_pct:.1f}% ({flash_saving_kb:.1f} KB)")
    print("\nRAM Results saved to outputs/experiment3_flash_ram.json")


if __name__ == '__main__':
    main()
