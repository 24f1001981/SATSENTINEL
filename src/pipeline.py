"""Shared protocol steps for every SATSENTINEL system (original and 3.0), so all of them are tuned in exactly the same way.
Step A  thresholding : NASA thresholding settings (p, error_buffer, smoothing_perc) chosen on the 20 VALIDATION channels (best F0.5).
Step B  refinement   : median/MAD boundary trimming (window, k_low, smoothing) chosen on validation mean IoU.
The test channels are never touched here. The first-best-wins rule and the grids are copied from scripts/03 so the original
LSTM system is reproduced exactly (checked in scripts/09)."""
import numpy as np
from .config import WINDOW
from .detection import make_score, rolling_stats, trim_intervals
from .metrics import channel_counts
from .nasa_eval import counts_nasa, prf_nasa

GRID_THR = [dict(p=p_, error_buffer=b_, smoothing_perc=s_) for p_ in (0.05, 0.13, 0.25) for b_ in (20, 50, 100) for s_ in (0.02, 0.05, 0.1)]
TRIM_SV = [("ewm", 10), ("center", 21)]
TRIM_GRID = [dict(window=w, k_low=k) for w in (500, 2000) for k in (1.5, 2, 3, 4, 6)]


def threshold_grid_on_val(interval_fn, val_ch, GT, grid=GRID_THR):
    """interval_fn(chan, **override) -> intervals. Returns one row per grid point with validation precision/recall/F0.5/FP."""
    rows = []
    for ov in grid:
        p, r, f05, tp, fp, fn = prf_nasa([counts_nasa(GT[c], interval_fn(c, **ov)) for c in val_ch])
        rows.append({**ov, "val_precision": p, "val_recall": r, "val_F0.5": f05, "val_FP": fp, "val_TP": tp, "val_FN": fn})
    return rows


def best_by_f05(rows):
    """First strictly-best validation F0.5 (identical to scripts/03)."""
    best, bf = None, -1
    for r in rows:
        if r["val_F0.5"] > bf:
            best, bf = r, r["val_F0.5"]
    return best


def thr_keys(row):
    return {k: row[k] for k in ("p", "error_buffer", "smoothing_perc")}


def tune_refinement(detected, score_raw, chans, val_ch, GT, N, allow_off=True):
    """Pick the trimming settings with the highest validation mean IoU. Returns (settings or None, val_iou_best, val_iou_off, trimmed).
    With allow_off=True trimming is only switched on if it beats 'no trimming' on validation IoU (ties -> off)."""
    def val_iou(iv):
        return float(np.mean([x for c in val_ch for x in channel_counts(N[c], GT[c], iv[c])["ious"]]))
    off = val_iou(detected)
    best_r, best_iou, caches = None, -1, {}
    for sv in TRIM_SV:
        score = {c: make_score(score_raw[c], *sv) for c in chans}
        stats = {c: {w: rolling_stats(score[c], w) for w in (500, 2000)} for c in chans}
        caches[sv] = (score, stats)
        for g in TRIM_GRID:
            iv = {c: trim_intervals(detected[c], score[c], stats[c][g["window"]], g["k_low"]) for c in val_ch}
            miou = val_iou(iv)
            if miou > best_iou:
                best_r, best_iou = {"sv": sv, **g}, miou
    if allow_off and not best_iou > off:
        return None, best_iou, off, {c: [tuple(x) for x in detected[c]] for c in chans}
    score, stats = caches[tuple(best_r["sv"])]
    trimmed = {c: trim_intervals(detected[c], score[c], stats[c][best_r["window"]], best_r["k_low"]) for c in chans}
    return best_r, best_iou, off, trimmed
