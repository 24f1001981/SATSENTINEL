"""SATSENTINEL 4.0 / Experiment 1: ADAPTIVE thresholding on a frozen predictor's error.
Why: in the 3.0 diagnosis, ~half of the missed events had a strong TCN error signal but the channel ended with nothing flagged, because NASA's pruning
only keeps a candidate if its peak clearly out-peaks the next-highest peak (including the channel's own normal error), a rule that depends on OTHER peaks.
Here a candidate is judged only against ITS OWN LOCAL error distribution:
  1. smooth the error (EWMA, span s)
  2. local robust baseline: rolling median and MAD of the smoothed error over a centred window B  ->  z(t) = (e(t) - median) / max(1.4826 MAD, SIGMA_FLOOR)
  3. a run of z > k_lo is a candidate; it is accepted if its peak z >= k_hi, its peak error >= ABS_GUARD (the same absolute guard NASA uses) and it lasts >= MIN_LEN
  4. accepted runs closer than MERGE samples are merged.
No label, no other event and no global pruning rule enters. Everything is computed from the test telemetry error only (like NASA's thresholding)."""
import numpy as np
import pandas as pd
from .config import WINDOW

SIGMA_FLOOR = 0.02      # error units (telemetry is scaled to [-1, 1]) - keeps z finite where the error is almost exactly constant
ABS_GUARD = 0.05        # NASA's own absolute guard: max smoothed error must exceed 0.05
MIN_LEN = 10
MERGE = 50


def local_z(err, span, B, mode="local"):
    """mode 'local'     : centred rolling median / MAD over B samples                       (V1)
       mode 'global'    : one median / MAD for the whole channel (control: no local adaptivity) (V2)
       mode 'lowerhalf' : rolling 25th percentile as baseline, (median - q25)/0.6745 as scale - hard to shift by long events (V3)"""
    e = pd.Series(np.asarray(err, float)[WINDOW:])
    es = e.ewm(span=span).mean()
    mp = max(B // 4, 10)
    if mode == "global":
        med = np.median(es.values); mad = np.median(np.abs(es.values - med))
        return ((es - med) / max(1.4826 * mad, SIGMA_FLOOR)).values, es.values
    if mode == "lowerhalf":
        r = es.rolling(B, center=True, min_periods=mp)
        q25 = r.quantile(0.25).bfill().ffill(); q50 = r.median().bfill().ffill()
        return ((es - q25) / np.maximum((q50 - q25) / 0.6745, SIGMA_FLOOR)).values, es.values
    med = es.rolling(B, center=True, min_periods=mp).median().bfill().ffill()
    mad = (es - med).abs().rolling(B, center=True, min_periods=mp).median().bfill().ffill()
    z = (es - med) / np.maximum(1.4826 * mad, SIGMA_FLOOR)
    return z.values, es.values


def detect(z, es, k_hi, k_lo, min_len=MIN_LEN, merge=MERGE, abs_guard=ABS_GUARD):
    m = np.concatenate([[0], (z > k_lo).astype(np.int8), [0]])
    d = np.diff(m); starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    runs = [(a, b) for a, b in zip(starts, ends) if b - a + 1 >= min_len and z[a:b + 1].max() >= k_hi and es[a:b + 1].max() >= abs_guard]
    out = []
    for a, b in runs:
        if out and a - out[-1][1] <= merge:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(int(a) + WINDOW, int(b) + WINDOW) for a, b in out]


GRID = [dict(span=s, B=B, k_hi=kh, k_lo=kl) for s in (30, 105) for B in (1000, 3000) for kh in (4, 5, 6, 8, 12, 20) for kl in (2, 3)]


# wider grid used for the V1/V2/V3 comparison (the first run's grid hit its permissive edge)
GRID2 = [dict(span=sp, B=B, k_hi=kh, k_lo=kl) for sp in (30, 105) for B in (1000, 3000) for kh in (3, 4, 5, 6, 8, 12, 20) for kl in (1.5, 2, 3) if kl < kh]
