"""
Domain C preprocessing: SKAB CSV telemetry -> z-score normalized windows.
Output shape per window: [8, 60] (8 sensors, 60 time steps)
Normal pool: anomaly_free.csv + pre-anomaly segments of experiment files.
Split ordering: test files first (seed=42), then val (seed=43), then finetune (rest).
"""
import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='outputs/v2', help='Output directory (preserves outputs/ v1)')
    parser.add_argument('--norm', default='percal', choices=['percal', 'global'],
                        help='percal: per-file first-K=100 healthy calibration (Option B); global: anomaly-free[:70%%] stats (Option A)')
    parser.add_argument('--cal-k', type=int, default=100, help='Calibration rows per file for --norm percal')
    args = parser.parse_args()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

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

    # Fit normalization strictly on TRAIN normal data only (anomaly-free file, first 70%)
    if not af_path:
        print("ERROR: anomaly-free.csv required for train-only normalization. Halting.", file=sys.stderr)
        sys.exit(1)

    af_raw = load_skab_csv(af_path[0])  # [T, 8], raw
    K = args.cal_k
    guard = WIN_LEN

    if args.norm == 'percal':
        def cal_mu(a):
            return a[:K].mean(axis=0, keepdims=True)

        def cal_sd(a):
            return a[:K].std(axis=0, keepdims=True)

        t_end_af = int(0.70 * len(af_raw))
        # Calibrate anomaly-free.csv per 1000-row segment (first K=100 rows per chunk)
        # so slow thermal drift on ch5/ch0/ch1 doesn't shift later train_normal af windows
        seg_len = 1000
        af_centered_chunks = []
        af_train_wins = []
        for s in range(0, t_end_af, seg_len):
            chunk = af_raw[s:min(s + seg_len, t_end_af)]
            if len(chunk) <= K + WIN_LEN:
                continue
            af_centered_chunks.append(chunk[K:] - cal_mu(chunk))

        rows = list(af_centered_chunks)
        ft_loaded = [load_fault_file(f) for f in finetune_files]
        for data_raw, labels_raw in ft_loaded:
            fa = int(np.argmax(labels_raw > 0)) if labels_raw.max() > 0 else len(labels_raw)
            if fa > K + WIN_LEN:
                rows.append(data_raw[K:fa] - cal_mu(data_raw))
        pool = np.concatenate(rows, axis=0)
        scale = np.maximum(pool.std(axis=0, keepdims=True), 1e-6)
        mu = cal_mu(af_raw)

        # Diagnostic: show how much K=100 sd_K was amplifying channels vs pooled scale
        exp_sds = np.stack([cal_sd(d)[0] for d, _ in ft_loaded], axis=0)
        print("Domain C sd_K / SCALE (median across ft files):", np.round(np.median(exp_sds / scale, axis=0), 4))
        print("Domain C pooled SCALE:", np.round(scale[0], 6))

        def prep_file(data, labels=None):
            x = (data - cal_mu(data))[K:] / scale
            return x, (None if labels is None else labels[K:])

        train_normal = []
        for cc in af_centered_chunks:
            train_normal.extend(sliding_windows(cc / scale, WIN_LEN, WIN_STEP))
        train_normal_src = [0] * len(train_normal)
        val_normal = []
        test_normal_extra = []
    else:
        t_end_raw = int(0.70 * len(af_raw))
        mu = af_raw[:t_end_raw].mean(axis=0, keepdims=True)
        scale = np.maximum(af_raw[:t_end_raw].std(axis=0, keepdims=True), 1e-6)

        def prep_file(data, labels=None):
            return (data - mu) / scale, labels

        af, _ = prep_file(af_raw)
        T = len(af)
        t_end = int(0.70 * T)
        v_end = int(0.85 * T)
        tr_start, tr_end = 0, t_end
        va_start, va_end = t_end + guard, v_end
        te_start, te_end = v_end + guard, T
        tr_slice, va_slice, te_slice = af[tr_start:tr_end], af[va_start:va_end], af[te_start:te_end]
        last_tr_end = tr_start + ((len(tr_slice) - WIN_LEN) // WIN_STEP) * WIN_STEP + WIN_LEN
        last_va_end = va_start + ((len(va_slice) - WIN_LEN) // WIN_STEP) * WIN_STEP + WIN_LEN
        assert last_tr_end <= va_start, f"Train/val overlap: last_tr_end={last_tr_end} > va_start={va_start}"
        assert last_va_end <= te_start, f"Val/test overlap: last_va_end={last_va_end} > te_start={te_start}"
        train_normal = list(sliding_windows(tr_slice, WIN_LEN, WIN_STEP))
        train_normal_src = [0] * len(train_normal)
        val_normal = list(sliding_windows(va_slice, WIN_LEN, WIN_STEP))
        test_normal_extra = list(sliding_windows(te_slice, WIN_LEN, WIN_STEP))

    # Pre-anomaly segments of fine-tuning files go to TRAIN normals only
    for f in finetune_files:
        data_raw, labels_raw = load_fault_file(f)
        data_z, labels = prep_file(data_raw, labels_raw)
        first_anom = int(np.argmax(labels > 0)) if labels.max() > 0 else len(labels)
        if first_anom > WIN_LEN:
            pw = list(sliding_windows(data_z[:first_anom], WIN_LEN, WIN_STEP))
            train_normal.extend(pw)
            train_normal_src.extend([1] * len(pw))

    def windows_to_array(wins):
        if not wins:
            return np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32), np.empty(0, dtype=np.int64)
        X = np.stack(wins, axis=0).astype(np.float32)
        y = np.zeros(len(wins), dtype=np.int64)
        return X, y

    X_tn, y_tn = windows_to_array(train_normal)
    X_vn, y_vn = windows_to_array(val_normal)

    np.savez_compressed(os.path.join(out_dir, 'domain_C_train_normal.npz'),
                        X=X_tn, y=y_tn, source=np.array(train_normal_src, dtype=np.int64))
    np.savez_compressed(os.path.join(out_dir, 'domain_C_norm_stats.npz'),
                        mu=mu, sd=scale, norm=np.array(args.norm), cal_k=np.array(K if args.norm == 'percal' else 0))
    print(f"Domain C [{args.norm}, K={K if args.norm == 'percal' else 0}] train_normal: {X_tn.shape} "
          f"(guard={guard}, val_normal_af={X_vn.shape[0]}, test_normal_af={len(test_normal_extra)})")

    ft_X, ft_y = [], []
    for f in finetune_files:
        data_raw, labels_raw = load_fault_file(f)
        data_z, labels = prep_file(data_raw, labels_raw)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        for si, w in enumerate(wins):
            s = si * WIN_STEP
            ft_X.append(w)
            ft_y.append(int(labels[s:s + WIN_LEN].max()))

    if ft_X:
        X_ft = np.stack(ft_X).astype(np.float32)
        y_ft = np.array(ft_y, dtype=np.int64)
        mask = y_ft > 0
        if np.any(mask):
            np.savez_compressed(os.path.join(out_dir, 'domain_C_finetune_fault.npz'),
                                X=X_ft[mask], y=y_ft[mask])
            print(f"Domain C finetune_fault: {X_ft[mask].shape}")
        else:
            np.savez_compressed(os.path.join(out_dir, 'domain_C_finetune_fault.npz'),
                                X=np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32),
                                y=np.empty(0, dtype=np.int64))
    else:
        np.savez_compressed(os.path.join(out_dir, 'domain_C_finetune_fault.npz'),
                            X=np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32),
                            y=np.empty(0, dtype=np.int64))

    val_exp_X, val_exp_y = [], []
    for f in val_files:
        data_raw, labels_raw = load_fault_file(f)
        data_z, labels = prep_file(data_raw, labels_raw)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        for si, w in enumerate(wins):
            s = si * WIN_STEP
            lab = int(labels[s:s + WIN_LEN].max())
            if args.norm == 'percal' or lab > 0:
                val_exp_X.append(w)
                val_exp_y.append(lab)

    if val_exp_X:
        vfX = np.stack(val_exp_X).astype(np.float32)
        vfy = np.array(val_exp_y, dtype=np.int64)
        X_val = np.concatenate([X_vn, vfX], axis=0) if len(X_vn) else vfX
        y_val = np.concatenate([y_vn, vfy], axis=0) if len(y_vn) else vfy
    else:
        X_val, y_val = X_vn, y_vn

    np.savez_compressed(os.path.join(out_dir, 'domain_C_val.npz'), X=X_val, y=y_val)
    print(f"Domain C val: {X_val.shape} (pos={(y_val > 0).sum()}, neg={(y_val == 0).sum()})")

    test_X_list, test_y_list, test_src_list = [], [], []
    for w in test_normal_extra:
        test_X_list.append(w)
        test_y_list.append(0)
        test_src_list.append(0)  # 0 = anomaly-free

    # Test files: single pass, per-file calibration (or global), no duplicate pre-anomaly block
    unit_X_test, unit_y_test = [], []
    for f in test_files:
        data_raw, labels_raw = load_fault_file(f)
        data_z, labels = prep_file(data_raw, labels_raw)
        wins = sliding_windows(data_z, WIN_LEN, WIN_STEP)
        file_X, file_y = [], []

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
        test_src_list.extend([1] * len(file_X))  # 1 = experiment file

    if test_X_list:
        X_test = np.stack(test_X_list).astype(np.float32)
        y_test = np.array(test_y_list, dtype=np.int64)
        src_test = np.array(test_src_list, dtype=np.int64)
    else:
        X_test = np.empty((0, N_SENSORS, WIN_LEN), dtype=np.float32)
        y_test = np.empty(0, dtype=np.int64)
        src_test = np.empty(0, dtype=np.int64)

    np.savez_compressed(os.path.join(out_dir, 'domain_C_test.npz'), X=X_test, y=y_test, source=src_test)
    np.savez_compressed(os.path.join(out_dir, 'domain_C_test_byunit.npz'),
                        unit_X=np.array(unit_X_test, dtype=object),
                        unit_y=np.array(unit_y_test, dtype=object))
    print(f"Domain C test: {X_test.shape} (pos={(y_test > 0).sum()}, neg={(y_test == 0).sum()}, exp_only={(src_test == 1).sum()})")
    print(f"Domain C preprocessing complete -> {out_dir}")


if __name__ == '__main__':
    main()
