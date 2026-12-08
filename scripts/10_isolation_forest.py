"""SATSENTINEL 3.0 / Phase 3: Isolation Forest anomaly scores on statistical telemetry-window features.
Fitted on each channel's TRAINING telemetry only; scores the test telemetry (validation and test channels alike). One file per channel, per seed."""
import sys, time; sys.path.insert(0, ".")
import numpy as np
from src.config import SCORES_DIR, SEEDS
from src.data import load_labels
from src.iforest import iforest_score

chans = load_labels().chan_id.tolist(); t0 = time.time()
for seed in SEEDS:
    out = SCORES_DIR / f"iforest_seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    for c in chans:
        if not (out / f"{c}.npz").exists():
            np.savez_compressed(out / f"{c}.npz", score=iforest_score(c, seed))
    print(f"seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
