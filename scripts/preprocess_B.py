"""
Domain B preprocessing: pipe acoustic .wav files -> STFT spectrograms.
Pipeline: polyphase resample to 8 kHz -> log-STFT (nperseg=512, noverlap=256)
-> per-frequency standardization using train normal statistics only.
Output shape per window: [3, 257, N_frames] (3 channels, 257 freq bins)
Split: 70/15/15 by file.
"""
from math import gcd
import glob
import os
import sys
import numpy as np
import scipy.signal

try:
    import soundfile as sf
    def read_audio(path):
        return sf.read(path)
except ImportError:
    import scipy.io.wavfile as wav
    def read_audio(path):
        sr, data = wav.read(path)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128.0) / 128.0
        return data.astype(np.float32), sr

TARGET_SR = 8000
NPERSEG = 512
NOVERLAP = 256
WIN_SEC = 1.0   # 1-second windows at 8kHz = 8000 samples
WIN_STEP_SEC = 0.5


def resample_to_8k(audio, orig_sr):
    if orig_sr == TARGET_SR:
        return audio
    g = gcd(TARGET_SR, orig_sr)
    up = TARGET_SR // g
    down = orig_sr // g
    if audio.ndim == 1:
        return scipy.signal.resample_poly(audio, up, down)
    else:
        return np.stack([
            scipy.signal.resample_poly(audio[:, c], up, down)
            for c in range(audio.shape[1])
        ], axis=1)


def stft_multichannel(audio_8k, n_channels=3):
    """Returns [n_channels, 257, N_frames]"""
    if audio_8k.ndim == 1:
        audio_8k = np.stack([audio_8k] * n_channels, axis=1)
    elif audio_8k.shape[1] < n_channels:
        repeat_factor = int(np.ceil(n_channels / audio_8k.shape[1]))
        audio_8k = np.tile(audio_8k, (1, repeat_factor))[:, :n_channels]
    elif audio_8k.shape[1] > n_channels:
        audio_8k = audio_8k[:, :n_channels]

    specs = []
    for c in range(n_channels):
        _, _, Zxx = scipy.signal.stft(
            audio_8k[:, c], fs=TARGET_SR,
            nperseg=NPERSEG, noverlap=NOVERLAP
        )
        specs.append(np.log1p(np.abs(Zxx)))  # [257, N_frames]
    return np.stack(specs, axis=0).astype(np.float32)  # [3, 257, N_frames]


def sliding_windows_audio(audio, win_samples, step_samples):
    windows = []
    n = len(audio) if audio.ndim == 1 else audio.shape[0]
    for start in range(0, n - win_samples + 1, step_samples):
        windows.append(audio[start:start + win_samples])
    return windows


def process_file(path, label, win_samples, step_samples):
    try:
        audio, sr = read_audio(path)
    except Exception as e:
        print(f"Warning: could not read {path}: {e}", file=sys.stderr)
        return np.empty((0, 3, 257, 33), dtype=np.float32), np.empty(0, dtype=np.int64)

    audio_8k = resample_to_8k(audio, sr)
    if audio_8k.ndim == 1:
        audio_8k = audio_8k[:, None]
    windows = sliding_windows_audio(audio_8k, win_samples, step_samples)
    specs = [stft_multichannel(w) for w in windows]
    if not specs:
        return np.empty((0, 3, 257, 33), dtype=np.float32), np.empty(0, dtype=np.int64)
    X = np.stack(specs, axis=0).astype(np.float32)  # [N, 3, 257, N_frames]
    y = np.full(len(specs), label, dtype=np.int64)
    return X, y


def main():
    os.makedirs('outputs', exist_ok=True)
    win_samples = int(WIN_SEC * TARGET_SR)
    step_samples = int(WIN_STEP_SEC * TARGET_SR)

    normal_files = sorted(set(
        glob.glob('data/domain_B/normal/**/*.wav', recursive=True) +
        glob.glob('data/domain_B/normal/*.wav')
    ))
    leak_files = sorted(set(
        glob.glob('data/domain_B/leak/**/*.wav', recursive=True) +
        glob.glob('data/domain_B/leak/*.wav')
    ))

    if not normal_files and not leak_files:
        print("ERROR: No .wav files found in data/domain_B/. Halting.", file=sys.stderr)
        sys.exit(1)

    print(f"Domain B: found {len(normal_files)} normal files and {len(leak_files)} leak files.")

    def split_files(files, ratios=(0.70, 0.15, 0.15), seed=42):
        if not files:
            return [], [], []
        if len(files) == 1:
            return files, files, files
        if len(files) == 2:
            return [files[0]], [files[1]], [files[1]]
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(files))
        n_test = max(1, int(ratios[2] * len(files)))
        n_val = max(1, int(ratios[1] * len(files)))
        n_train = max(1, len(files) - n_val - n_test)
        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]
        return [files[i] for i in train_idx], [files[i] for i in val_idx], [files[i] for i in test_idx]

    def build_split(file_list_normal, file_list_leak):
        Xs, ys = [], []
        for f in file_list_normal:
            X, y = process_file(f, 0, win_samples, step_samples)
            if len(X):
                Xs.append(X)
                ys.append(y)
        for f in file_list_leak:
            X, y = process_file(f, 1, win_samples, step_samples)
            if len(X):
                Xs.append(X)
                ys.append(y)
        if not Xs:
            return np.empty((0, 3, 257, 33), dtype=np.float32), np.empty(0, dtype=np.int64)
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0)

    n_train, n_val, n_test = split_files(normal_files)
    l_train, l_val, l_test = split_files(leak_files)

    X_train, y_train = build_split(n_train, l_train)
    X_val, y_val = build_split(n_val, l_val)
    X_test, y_test = build_split(n_test, l_test)

    # Fit per-frequency standardization strictly on normal training windows
    X_train_norm = X_train[y_train == 0]
    mu_B = X_train_norm.mean(axis=(0, 3), keepdims=True)
    sd_B = X_train_norm.std(axis=(0, 3), keepdims=True) + 1e-5

    for split_name, X_s, y_s in [('train', X_train, y_train),
                                 ('val',   X_val,   y_val),
                                 ('test',  X_test,  y_test)]:
        X_std = ((X_s - mu_B) / sd_B).astype(np.float32) if len(X_s) else X_s
        np.savez_compressed(f'outputs/domain_B_{split_name}.npz', X=X_std, y=y_s)
        print(f"Domain B {split_name}: {X_std.shape}")

    # Save per-file arrays for bootstrap (unit = recording), standardized with mu_B, sd_B
    unit_X, unit_y = [], []
    for uid, f in enumerate(n_test + l_test):
        label = 0 if uid < len(n_test) else 1
        X, y = process_file(f, label, win_samples, step_samples)
        if len(X):
            unit_X.append(((X - mu_B) / sd_B).astype(np.float32))
            unit_y.append(y)
    np.savez_compressed('outputs/domain_B_test_byunit.npz',
                        unit_X=np.array(unit_X, dtype=object),
                        unit_y=np.array(unit_y, dtype=object))
    print(f"Domain B test_byunit: {len(unit_X)} units saved.")
    print("Domain B preprocessing complete.")


if __name__ == '__main__':
    main()
