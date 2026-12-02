"""Boundary trimming (SATSENTINEL's localisation step). Detection itself is NASA's thresholding (src/nasa_eval.py)."""
import numpy as np
import pandas as pd
from .config import WINDOW


def make_score(error, smooth="center", span=21):
    """Smoothed prediction error. 'ewm' = causal (lags behind the event), 'center' = centered moving average."""
    s = pd.Series(np.asarray(error, dtype=float))
    out = (s.ewm(span=span, adjust=False).mean() if smooth == "ewm" else s.rolling(span, center=True, min_periods=1).mean()).to_numpy().copy()
    out[:WINDOW] = 0.0
    return out


def rolling_stats(score, window):
    """Local median and MAD of the score (computed once, reused)."""
    s = pd.Series(score[WINDOW:])
    med = s.rolling(window, center=True, min_periods=50).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=50).median()
    return med.to_numpy(), mad.to_numpy()


def trim_intervals(intervals, score, stats, k_low):
    """Keep every detected interval but tighten its start/end to the first/last point inside it whose score is above
    a LOW threshold (local median + k_low * robust std). Intervals with no such point stay unchanged, so the number
    of detected events never changes - only their boundaries. Uses no ground truth."""
    med, mad = stats
    low = np.zeros(len(score), dtype=bool)
    low[WINDOW:] = score[WINDOW:] > med + k_low * 1.4826 * (mad + 1e-6)
    out = []
    for s, e in intervals:
        idx = np.where(low[s:e + 1])[0]
        out.append((int(s + idx[0]), int(s + idx[-1])) if len(idx) else (int(s), int(e)))
    return out
