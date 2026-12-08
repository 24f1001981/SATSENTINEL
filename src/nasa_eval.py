"""NASA/Telemanom evaluation protocol + the ORIGINAL Telemanom thresholding code.

- counts_nasa(): same TP/FP/FN logic as Detector.evaluate_sequences in the original repo
  (a true anomaly sequence is found if ANY predicted sequence overlaps it).
- telemanom_intervals(): runs the original errors.py (copied unchanged into telemanom_repro/)
  on a channel's predictions. Only the window length l_s is set to OUR model's window."""
import os, sys, types, tempfile
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "telemanom_repro"))
import errors_original as _eo                      # noqa: E402  (NASA's code, unchanged)
from .data import load_channel                     # noqa: E402

_TMP = tempfile.mkdtemp()                          # original code saves smoothed errors to disk
os.makedirs(os.path.join(_TMP, "data", "run", "smoothed_errors"), exist_ok=True)
CFG = dict(window_size=30, batch_size=70, smoothing_perc=0.05, error_buffer=100, p=0.13)   # from NASA config.yaml


def telemanom_intervals(chan_id, pred, window, **override):
    """Original Telemanom smoothing, dynamic thresholding and pruning -> list of (start, end)."""
    _, test = load_channel(chan_id)
    cfg = types.SimpleNamespace(l_s=window, **{**CFG, **override})
    ch = types.SimpleNamespace(id=chan_id, y_test=test[window:, 0:1], y_hat=np.asarray(pred[window:], dtype=float))
    cwd = os.getcwd(); os.chdir(_TMP)
    try:
        e = _eo.Errors(ch, cfg, "run")
        e.process_batches(ch)
    finally:
        os.chdir(cwd)
    return [(int(a), int(b)) for a, b in e.E_seq]


def counts_nasa(gt, pred):
    """TP / FP / FN exactly as the original evaluate_sequences counts them."""
    if len(pred) == 0:
        return {"tp": 0, "fp": 0, "fn": len(gt)}
    tp, fp, matched = 0, 0, []
    for p in pred:
        hit = [i for i, g in enumerate(gt) if min(p[1], g[1]) >= max(p[0], g[0])]
        if hit:
            if hit[0] not in matched:
                matched.append(hit[0]); tp += 1
        else:
            fp += 1
    return {"tp": tp, "fp": fp, "fn": len(gt) - len(matched)}


def prf_nasa(counts):
    tp = sum(c["tp"] for c in counts); fp = sum(c["fp"] for c in counts); fn = sum(c["fn"] for c in counts)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, fbeta(p, r, 0.5), tp, fp, fn


def fbeta(p, r, beta=0.5):
    """F_beta = (1+b^2) P R / (b^2 P + R); beta=0.5 gives 1.25PR / (0.25P + R)."""
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if (beta ** 2 * p + r) else 0.0


def telemanom_intervals_from_score(chan_id, score, window, **override):
    """Same original Telemanom smoothing / dynamic thresholding / pruning, but fed a precomputed anomaly SCORE (>= 0).
    The original code computes e = |y_hat - y_test|, so we hand it y_hat = y_test + score -> e = score exactly.
    y_test stays the real telemetry, so the original scale guards (5% of the telemetry range) keep their meaning.
    Used for the isolation-forest and fused scores of SATSENTINEL 3.0 (matched controls are in the same score path)."""
    _, test = load_channel(chan_id)
    y = test[window:, 0:1].astype(float)
    return _run(chan_id, y, y[:, 0] + np.asarray(score[window:], dtype=float), window, override)


def _run(chan_id, y_test, y_hat, window, override):
    cfg = types.SimpleNamespace(l_s=window, **{**CFG, **override})
    ch = types.SimpleNamespace(id=chan_id, y_test=y_test, y_hat=y_hat)
    cwd = os.getcwd(); os.chdir(_TMP)
    try:
        e = _eo.Errors(ch, cfg, "run")
        e.process_batches(ch)
    finally:
        os.chdir(cwd)
    return [(int(a), int(b)) for a, b in e.E_seq]
