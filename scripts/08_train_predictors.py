"""SATSENTINEL 3.0 / Phase 2: train the alternative predictors (GRU, TCN) with EXACTLY the same data, window (50), width (32),
epochs (5), optimiser, batch size and seeds as the original LSTM. Resumable, one file per channel.
Usage: python scripts/08_train_predictors.py gru tcn            (all seeds from src/config.py)
       python scripts/08_train_predictors.py gru --seeds 0 1    (choose seeds)
       python scripts/08_train_predictors.py gru --budget 270   (stop cleanly after ~270 s; run again to continue)"""
import sys, time; sys.path.insert(0, ".")
import numpy as np
from src.config import SCORES_DIR, SEEDS
from src.data import load_labels
from src.training import train_and_score

args = sys.argv[1:]
budget = float(args[args.index("--budget") + 1]) if "--budget" in args else 1e9
seeds = [int(a) for a in args[args.index("--seeds") + 1:] if a.isdigit()] if "--seeds" in args else SEEDS
models = [a for a in args if a in ("lstm", "gru", "tcn")]
chans = load_labels().chan_id.tolist(); t0 = time.time(); done = 0
for model in models:
    for seed in seeds:
        out = SCORES_DIR / f"{model}_seed{seed}"; out.mkdir(parents=True, exist_ok=True)
        for i, c in enumerate(chans, 1):
            if (out / f"{c}.npz").exists():
                continue
            if time.time() - t0 > budget:
                print(f"budget reached after {done} channels - run again to continue", flush=True); sys.exit(0)
            pred, err = train_and_score(c, seed, model)
            np.savez_compressed(out / f"{c}.npz", pred=pred, error=err); done += 1
        print(f"[{model} seed {seed}] complete ({time.time()-t0:.0f}s)", flush=True)
print("ALL DONE", flush=True)
