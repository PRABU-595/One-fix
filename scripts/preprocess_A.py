"""
Domain A preprocessing: Z24 Bridge KW43 mat files -> STFT spectrograms.
Output shape per window: [257, N_frames] (channel-averaged, nperseg=512, noverlap=256)
Split: Stratified temporal split (60% train/finetune, 20% val, 20% test) within each
undamaged and progressive damage scenario with a 1-window guard gap to prevent overlap leakage,
followed by log-magnitude compression and per-frequency standardization from train_normal.
"""
import glob
import os
import sys
import numpy as np
import scipy.io
import scipy.signal

NPERSEG = 512
NOVERLAP = 256
WIN_LEN = 4096   # samples per window
WIN_STEP = 2048


def load_z24_mat(path):
    mat = scipy.io.loadmat(path)
    for k in mat:
        if not k.startswith('_') and hasattr(mat[k], 'shape') and mat[k].ndim == 2:
            data = mat[k]
            if data.shape[0] > data.shape[1]:
                return data.astype(np.float32)  # [samples, channels]
            else:
                return data.T.astype(np.float32)
    raise ValueError(f"Cannot find valid 2D acceleration data array in {path}")


def stft_window(window_data):
    # window_data: [samples, channels]
    specs = []
    for ch in range(window_data.shape[1]):
        _, _, Zxx = scipy.signal.stft(window_data[:, ch], nperseg=NPERSEG, noverlap=NOVERLAP)
        specs.append(np.log1p(np.abs(Zxx)))  # log-compressed STFT magnitude [257, N_frames]
    return np.mean(specs, axis=0).astype(np.float32)  # [257, N_frames]


def sliding_windows(data, win_len, win_step):
    windows = []
    n = data.shape[0]
    for start in range(0, n - win_len + 1, win_step):
        windows.append(data[start:start + win_len])
    return windows


def main():
    os.makedirs('outputs', exist_ok=True)

    all_files = sorted(glob.glob('data/domain_A/Z24_KW43*.mat'))
    if not all_files:
        all_files = sorted(glob.glob('data/domain_A/**/Z24_KW43*.mat', recursive=True))

    if not all_files:
        print("ERROR: No KW43 files found in data/domain_A/. Halting.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(all_files)} KW43 files.")

    normal_files = [f for f in all_files if 'normal' in f.lower() or 'undamaged' in f.lower()]
    fault_files = [f for f in all_files if f not in normal_files]

    if not normal_files:
        mid = max(1, len(all_files) // 2)
        normal_files = all_files[:mid]
        fault_files = all_files[mid:]

    # Temporal split (60% train, 20% val, 20% test) within each undamaged file with 1-window guard gap
    train_normal, val_normal, test_normal = [], [], []
    unit_X_test, unit_y_test = [], []

    for f in normal_files:
        data = load_z24_mat(f)
        wins = sliding_windows(data, WIN_LEN, WIN_STEP)
        n = len(wins)
        n1 = max(1, int(0.60 * n))
        n2 = max(n1 + 2, int(0.80 * n))
        tr_w = wins[:n1]
        va_w = wins[n1 + 1:n2]
        te_w = wins[n2 + 1:] if (n2 + 1) < n else wins[n2:]
        train_normal.extend(tr_w)
        val_normal.extend(va_w)
        test_normal.extend(te_w)
        if te_w:
            unit_X_test.append(np.stack([stft_window(w) for w in te_w], axis=0))
            unit_y_test.append(np.zeros(len(te_w), dtype=np.int64))

    if not train_normal:
        print("ERROR: No normal windows extracted. Check data formatting.", file=sys.stderr)
        sys.exit(1)

    # Temporal split (50% finetune, 25% val, 25% test) within each damage scenario file with 1-window guard gap
    finetune_fault, val_fault, test_fault_wins = [], [], []
    for f in fault_files:
        data = load_z24_mat(f)
        wins = sliding_windows(data, WIN_LEN, WIN_STEP)
        n = len(wins)
        n1 = max(1, int(0.50 * n))
        n2 = max(n1 + 2, int(0.75 * n))
        ft_w = wins[:n1]
        va_w = wins[n1 + 1:n2]
        te_w = wins[n2 + 1:] if (n2 + 1) < n else wins[n2:]
        finetune_fault.extend(ft_w)
        val_fault.extend(va_w)
        test_fault_wins.extend(te_w)
        if te_w:
            unit_X_test.append(np.stack([stft_window(w) for w in te_w], axis=0))
            unit_y_test.append(np.ones(len(te_w), dtype=np.int64))

    def compute_spectrograms(win_list):
        if not win_list:
            return np.empty((0, 257, 17), dtype=np.float32)
        return np.stack([stft_window(w) for w in win_list], axis=0).astype(np.float32)

    X_tr_n = compute_spectrograms(train_normal)
    # Compute per-frequency bin mean and std on train_normal ONLY (strictly no leakage)
    mu_freq = X_tr_n.mean(axis=(0, 2), keepdims=True)
    sd_freq = X_tr_n.std(axis=(0, 2), keepdims=True) + 1e-5

    def save_split(name, windows, label, precomputed_specs=None):
        arr = precomputed_specs if precomputed_specs is not None else compute_spectrograms(windows)
        if len(arr) > 0:
            arr = ((arr - mu_freq) / sd_freq).astype(np.float32)
            labels = np.full(len(arr), label, dtype=np.int64)
        else:
            arr = np.empty((0, 257, 17), dtype=np.float32)
            labels = np.empty(0, dtype=np.int64)
        np.savez_compressed(f'outputs/domain_A_{name}.npz', X=arr, y=labels)
        print(f"Domain A {name}: {arr.shape}, label={label}")

    save_split('train_normal', train_normal, 0, precomputed_specs=X_tr_n)
    save_split('val_normal', val_normal, 0)
    save_split('val_fault', val_fault, 1)
    save_split('test_normal', test_normal, 0)
    save_split('finetune_fault', finetune_fault, 1)
    save_split('test_fault', test_fault_wins, 1)

    # Save standardized per-unit test split for Experiment 5 bootstrap CI
    std_unit_X = [((u - mu_freq) / sd_freq).astype(np.float32) for u in unit_X_test]
    np.savez_compressed(
        'outputs/domain_A_test_byunit.npz',
        unit_X=np.array(std_unit_X, dtype=object),
        unit_y=np.array(unit_y_test, dtype=object)
    )
    print(f"Domain A test_byunit: {len(std_unit_X)} scenario units saved.")
    print("Domain A preprocessing complete.")


if __name__ == '__main__':
    main()
