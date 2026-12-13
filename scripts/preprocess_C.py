"""
Domain C preprocessing: SKAB CSV telemetry -> z-score normalized windows.
Output shape per window: [8, 60] (8 sensors, 60 time steps)
Normal pool: anomaly_free.csv + pre-anomaly segments of experiment files.
Split ordering: test files first (seed=42), then val (seed=43), then finetune (rest).
"""
import glob
import os
import sys
import numpy as np

WIN_LEN = 60
WIN_STEP = 30
N_SENSORS = 8

try:
    import pandas as pd
    def load_skab_csv(path):
        df = pd.read_csv(path, sep=';', parse_dates=['datetime'], index_col='datetime')
        drop_cols = [c for c in df.columns if 'anomaly' in c.lower() or 'changepoint' in c.lower()]
        df = df.drop(columns=drop_cols, errors='ignore')
        return df.values.astype(np.float32)[:, :N_SENSORS]

    def load_fault_file(path):
        df = pd.read_csv(path, sep=';', parse_dates=['datetime'], index_col='datetime')
        anomaly_cols = [c for c in df.columns if 'anomaly' in c.lower()]
        anomaly_col = anomaly_cols[0] if anomaly_cols else None
        labels = df[anomaly_col].values.astype(np.int64) if anomaly_col else np.zeros(len(df), dtype=np.int64)
        drop_cols = [c for c in df.columns if 'anomaly' in c.lower() or 'changepoint' in c.lower()]
        data = df.drop(columns=drop_cols, errors='ignore')
        data = data.values.astype(np.float32)[:, :N_SENSORS]
        return data, labels
except ImportError:
    import csv
    def load_skab_csv(path):
        rows = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=';')
            header = next(reader)
            for r in reader:
                if not r or len(r) < (1 + N_SENSORS):
                    continue
                rows.append([float(x) for x in r[1:1 + N_SENSORS]])
        return np.array(rows, dtype=np.float32)

    def load_fault_file(path):
        data_rows, label_list = [], []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=';')
            header = next(reader)
            anom_idx = -2
            for i, col in enumerate(header):
                if 'anomaly' in col.lower():
                    anom_idx = i
                    break
            for r in reader:
                if not r or len(r) < (1 + N_SENSORS):
                    continue
                data_rows.append([float(x) for x in r[1:1 + N_SENSORS]])
                label_list.append(int(float(r[anom_idx])))
        return np.array(data_rows, dtype=np.float32), np.array(label_list, dtype=np.int64)


def zscore(arr, eps=1e-8):
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True) + eps
    return (arr - mu) / sd


def sliding_windows(data, win_len, win_step):
    n = data.shape[0]
    wins = []
    for start in range(0, n - win_len + 1, win_step):
        wins.append(data[start:start + win_len].T)  # [N_SENSORS, WIN_LEN]
    return wins


def main():
    os.makedirs('outputs', exist_ok=True)

    af_path = glob.glob('data/domain_C/SKAB/data/anomaly-free/*.csv')
    if not af_path:
        af_path = glob.glob('data/domain_C/SKAB/**/anomaly-free.csv', recursive=True)

    exp_files = sorted(glob.glob('data/domain_C/SKAB/data/other/*.csv')) + \
                sorted(glob.glob('data/domain_C/SKAB/data/valve1/*.csv')) + \
                sorted(glob.glob('data/domain_C/SKAB/data/valve2/*.csv'))

    if not exp_files:
        exp_files = sorted(glob.glob('data/domain_C/SKAB/**/*.csv', recursive=True))

    exp_files = [f for f in exp_files if 'anomaly-free' not in f and 'anomaly_free' not in f]

    if not af_path and not exp_files:
        print("ERROR: No SKAB CSV files found in data/domain_C/. Halting.", file=sys.stderr)
        sys.exit(1)

    print(f"Domain C: found {len(af_path)} anomaly-free files and {len(exp_files)} experiment files.")

    rng_test = np.random.default_rng(42)
    rng_val = np.random.default_rng(43)

    all_idx = list(range(len(exp_files)))
    n_test = max(1, int(0.30 * len(exp_files)))
    test_idx = list(rng_test.choice(all_idx, size=min(n_test, len(all_idx)), replace=False))
    rem_idx = [i for i in all_idx if i not in test_idx]
    n_val = max(1, int(0.15 * len(exp_files)))
    val_idx = list(rng_val.choice(rem_idx, size=min(n_val, len(rem_idx)), replace=False))
    ft_idx = [i for i in rem_idx if i not in val_idx]

    test_files = [exp_files[i] for i in test_idx]
    val_files = [exp_files[i] for i in val_idx]
    finetune_files = [exp_files[i] for i in ft_idx]

    normal_segments = []
    if af_path:
        arr = zscore(load_skab_csv(af_path[0]))
        normal_segments.extend(sliding_windows(arr, WIN_LEN, WIN_STEP))

    for f in finetune_files:
        data, labels = load_fault_file(f)
        first_anom = np.argmax(labels > 0) if labels.max() > 0 else len(labels)
        if first_anom > WIN_LEN:
            pre = zscore(data[:first_anom])
            normal_segments.extend(sliding_windows(pre, WIN_LEN, WIN_STEP))

    n_total = len(normal_segments)
    n_tr = max(1, int(0.70 * n_total))
    n_v = max(n_tr + 1, int(0.85 * n_total))
    train_normal = normal_segments[:n_tr]
    val_normal = normal_segments[n_tr:n_v]

    def windows_to_array(wins):
        if not wins:
            return np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32), np.empty(0, dtype=np.int64)
        X = np.stack(wins, axis=0).astype(np.float32)
        y = np.zeros(len(wins), dtype=np.int64)
        return X, y

    X_tn, y_tn = windows_to_array(train_normal)
    X_vn, y_vn = windows_to_array(val_normal)

    np.savez_compressed('outputs/domain_C_train_normal.npz', X=X_tn, y=y_tn)
    print(f"Domain C train_normal: {X_tn.shape}")

    ft_X, ft_y = [], []
    for f in finetune_files:
        data, labels = load_fault_file(f)
        data_z = zscore(data)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        win_labels = []
        for start in range(0, len(data_z) - WIN_LEN + 1, WIN_STEP):
            win_labels.append(int(labels[start:start + WIN_LEN].max()))
        for w, lab in zip(wins, win_labels):
            ft_X.append(w)
            ft_y.append(lab)

    if ft_X:
        X_ft = np.stack(ft_X).astype(np.float32)
        y_ft = np.array(ft_y, dtype=np.int64)
        mask = y_ft > 0
        if np.any(mask):
            np.savez_compressed('outputs/domain_C_finetune_fault.npz',
                                X=X_ft[mask], y=y_ft[mask])
            print(f"Domain C finetune_fault: {X_ft[mask].shape}")
        else:
            np.savez_compressed('outputs/domain_C_finetune_fault.npz',
                                X=np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32),
                                y=np.empty(0, dtype=np.int64))
    else:
        np.savez_compressed('outputs/domain_C_finetune_fault.npz',
                            X=np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32),
                            y=np.empty(0, dtype=np.int64))

    val_fault_X, val_fault_y = [], []
    for f in val_files:
        data, labels = load_fault_file(f)
        data_z = zscore(data)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        for si, w in enumerate(wins):
            s = si * WIN_STEP
            lab = int(labels[s:s + WIN_LEN].max())
            if lab > 0:
                val_fault_X.append(w)
                val_fault_y.append(lab)

    if val_fault_X:
        vfX = np.stack(val_fault_X).astype(np.float32)
        vfy = np.array(val_fault_y, dtype=np.int64)
        X_val = np.concatenate([X_vn, vfX], axis=0) if len(X_vn) else vfX
        y_val = np.concatenate([y_vn, vfy], axis=0) if len(y_vn) else vfy
    else:
        X_val, y_val = X_vn, y_vn

    np.savez_compressed('outputs/domain_C_val.npz', X=X_val, y=y_val)
    print(f"Domain C val: {X_val.shape}")

    test_normal_extra = normal_segments[n_v:]
    test_X_list, test_y_list = [], []
    for w in test_normal_extra:
        test_X_list.append(w)
        test_y_list.append(0)

    unit_X_test, unit_y_test = [], []
    for f in test_files:
        data, labels = load_fault_file(f)
        data_z = zscore(data)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        file_X, file_y = [], []

        first_anom = np.argmax(labels > 0) if labels.max() > 0 else len(labels)
        if first_anom > WIN_LEN:
            pre = zscore(data[:first_anom])
            pre_wins = sliding_windows(pre, WIN_LEN, WIN_STEP)
            for w in pre_wins:
                file_X.append(w)
                file_y.append(0)

        for si, w in enumerate(wins):
            s = si * WIN_STEP
            lab = int(labels[s:s + WIN_LEN].max())
            file_X.append(w)
            file_y.append(lab)

        if file_X:
            unit_X_test.append(np.stack(file_X).astype(np.float32))
            unit_y_test.append(np.array(file_y, dtype=np.int64))
        test_X_list.extend(file_X)
        test_y_list.extend(file_y)

    if test_X_list:
        X_test = np.stack(test_X_list).astype(np.float32)
        y_test = np.array(test_y_list, dtype=np.int64)
    else:
        X_test = np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32)
        y_test = np.empty(0, dtype=np.int64)

    np.savez_compressed('outputs/domain_C_test.npz', X=X_test, y=y_test)
    np.savez_compressed('outputs/domain_C_test_byunit.npz',
                        unit_X=np.array(unit_X_test, dtype=object),
                        unit_y=np.array(unit_y_test, dtype=object))
    print(f"Domain C test: {X_test.shape}")
    print("Domain C preprocessing complete.")


if __name__ == '__main__':
    main()
