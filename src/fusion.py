"""Adaptive Score Fusion (SATSENTINEL 3.0, Phase 4).
1. Normalise: each detector's score is turned into a robust z-score using the channel's own median and MAD (no labels, nothing
   from training needed), negatives are cut to 0 and values are capped at CAP robust-sigmas and divided by CAP -> z_hat in [0, 1].
2. Fuse:  S(t) = ( w * zp^(1+g) + (1-w) * zi^(1+g) ) / ( w * zp^g + (1-w) * zi^g )      zp = predictor, zi = isolation forest
   w = fixed weight of the predictor; g = 'adaptivity'. g = 0 is the plain weighted average. For g > 0 the weights become
   w_k(t) ~ w_k * z_k(t)^g, so at every time step the detector that is MORE CONFIDENT gets MORE weight (g -> infinity is the max).
   w = 1 is the predictor alone and w = 0 is the isolation forest alone, in this same score path (the matched controls)."""
import numpy as np
from .config import WINDOW

CAP = 20.0
EPS = 1e-9


def normalise(score, start=WINDOW, cap=CAP, return_params=False):
    s = np.asarray(score, dtype=float)
    body = s[start:]
    med = np.median(body)
    mad = np.median(np.abs(body - med))
    scale = 1.4826 * mad
    if scale < 1e-9:
        scale = body.std()
    if scale < 1e-9:
        scale = 1.0
    z = np.clip((s - med) / scale, 0.0, cap) / cap
    z[:start] = 0.0
    return (z, med, scale) if return_params else z


def to_error_units(zfused, med_p, scale_p, cap=CAP):
    """Map a fused score in [0,1] back into the PREDICTOR's own error units (median + z * robust sigma). With w = 1 this returns the
    original prediction error (floored at its median, capped at median + CAP sigma), so the original Telemanom scale guards
    (5% of the telemetry range) act as they do for the LSTM/GRU/TCN systems."""
    return med_p + zfused * cap * scale_p


def fuse(zp, zi, w, g):
    if w >= 1.0:
        return zp.copy()
    if w <= 0.0:
        return zi.copy()
    if g == 0:
        return w * zp + (1 - w) * zi
    return (w * zp ** (1 + g) + (1 - w) * zi ** (1 + g)) / (w * zp ** g + (1 - w) * zi ** g + EPS)


# the fusion settings searched on validation (weight of predictor w, adaptivity g)
FUSION_GRID = [(w, 0.0) for w in (0.0, 0.25, 0.5, 0.75, 1.0)] + [(w, g) for g in (1.0, 2.0) for w in (0.25, 0.5, 0.75)]


def fusion_name(w, g):
    return f"w={w:.2f}" + (f", adaptive g={g:g}" if g else ", static")
