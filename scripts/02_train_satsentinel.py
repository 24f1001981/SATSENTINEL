"""Train SATSENTINEL's predictor on every labelled channel, once per seed (resumable).
Usage: python scripts/02_train_satsentinel.py            (seeds from src/config.py)
       python scripts/02_train_satsentinel.py 0 1 2 3 4  (choose seeds)"""
import sys, time; sys.path.insert(0, ".")
import numpy as np
from src.config import SCORES_DIR, SEEDS
from src.data import load_labels
from src.training import train_and_score

seeds = [int(a) for a in sys.argv[1:]] or SEEDS
chans = load_labels().chan_id.tolist(); t0 = time.time()
for seed in seeds:
    out = SCORES_DIR / f"lstm_seed{seed}"; out.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(chans, 1):
        if (out / f"{c}.npz").exists():
            continue
        pred, err = train_and_score(c, seed)
        np.savez_compressed(out / f"{c}.npz", pred=pred, error=err)
        print(f"[seed {seed}] {i}/{len(chans)} {c} ({time.time()-t0:.0f}s)", flush=True)
