"""Isolation Forest detector on statistical features of telemetry windows (SATSENTINEL 3.0, Phase 3).
For every time t >= WINDOW we describe the trailing window x[t-W+1..t] of the telemetry channel (column 0) by 17 simple statistics
(level, spread, extremes, trend, roughness, shape, plus how many commands arrived in the window), fit an Isolation Forest on the
TRAINING telemetry only, and score the test telemetry. Score = -score_samples (higher = more anomalous). No labels, no test data in fitting."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest
from .config import WINDOW
from .data import load_channel

FEATURES = ["mean", "std", "min", "max", "range", "median", "last", "last_minus_mean", "slope", "mean_abs_diff", "std_diff",
            "max_abs_diff", "skew", "kurtosis", "sign_changes", "cmd_changes", "cmd_active"]


def window_features(arr, W=WINDOW):
    """arr: (N, F) with column 0 = telemetry, others = commands. Returns (N, 17); row t describes the window ending at t (rows < W-1 are zeros)."""
    N = len(arr)
    win = sliding_window_view(arr[:, 0].astype(np.float64), W)                    # (N-W+1, W), row i ends at t=i+W-1
    m, sd = win.mean(1), win.std(1)
    d = np.diff(win, axis=1)
    tt = np.arange(W) - (W - 1) / 2
    z = (win - m[:, None]) / (sd[:, None] + 1e-9)
    others = arr[:, 1:]
    chg = np.concatenate([[0], (np.abs(np.diff(others, axis=0)).sum(1) > 0).astype(float)]) if others.shape[1] else np.zeros(N)
    cmd_changes = sliding_window_view(chg, W).sum(1)
    cmd_active = others.sum(1)[W - 1:] if others.shape[1] else np.zeros(N - W + 1)
    f = np.column_stack([m, sd, win.min(1), win.max(1), np.ptp(win, axis=1), np.median(win, axis=1), win[:, -1], win[:, -1] - m,
                         (win * tt).sum(1) / (tt ** 2).sum(), np.abs(d).mean(1), d.std(1), np.abs(d).max(1),
                         (z ** 3).mean(1), (z ** 4).mean(1) - 3, (np.sign(d[:, 1:]) != np.sign(d[:, :-1])).sum(1), cmd_changes, cmd_active])
    out = np.zeros((N, f.shape[1])); out[W - 1:] = f
    return out


def iforest_score(chan_id, seed, n_estimators=200):
    """Fit on training telemetry windows, score the test file. Returns an array of length len(test); first WINDOW entries are 0."""
    train, test = load_channel(chan_id)
    ftr = window_features(train)[WINDOW:]                 # same start index as the predictors
    fte = window_features(test)
    iso = IsolationForest(n_estimators=n_estimators, max_samples="auto", random_state=seed).fit(ftr)
    score = -iso.score_samples(fte)
    score[:WINDOW] = 0.0
    return score.astype(np.float32)
