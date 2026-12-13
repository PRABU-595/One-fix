import numpy as np

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    def roc_auc_score(y_true, y_score, multi_class=None, average=None):
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score)
        pos = y_score[y_true == 1]
        neg = y_score[y_true == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float('nan')
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))


def parse_env(path):
    """Safe key=value parser. Lines that are blank, start with #, or lack = are skipped."""
    result = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' not in line:
                continue
            key, _, val = line.partition('=')
            result[key.strip()] = val.strip()
    return result


def bootstrap_auroc_ci(y_true_by_unit, y_score_by_unit,
                       multiclass=False, n_resamples=1000, seed=42):
    """
    Bootstrap 95% CI for AUROC by resampling UNITS (recordings/files).
    y_true_by_unit, y_score_by_unit: lists of arrays, one per unit.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true_by_unit)
    if n == 0:
        return float('nan'), float('nan')
    boot = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = np.concatenate([y_true_by_unit[i] for i in idx])
        ys = np.concatenate([y_score_by_unit[i] for i in idx])
        if len(np.unique(yt)) < 2:
            continue
        try:
            a = roc_auc_score(yt, ys)
            boot.append(a)
        except Exception:
            continue
    if len(boot) < 10:
        return float('nan'), float('nan')
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
