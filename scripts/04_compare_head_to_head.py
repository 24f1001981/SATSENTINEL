"""Experiment B: NASA original vs SATSENTINEL on the SAME 61 test channels, same labels, same evaluation code.
Needs results/nasa_original_intervals.json (made by nasa_original/collect_nasa_results.py after running the original code).
Without it, only SATSENTINEL numbers are produced and the NASA column says 'not run yet'."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import RESULTS_DIR, SCORES_DIR, SEEDS
from src.data import load_labels, get_intervals, split_channels
from src.evaluate import channel_parts, aggregate, MAIN_METRICS, HIGHER_BETTER

labels = load_labels(); val_ch, test_ch = split_channels(labels)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
seed_files = sorted((RESULTS_DIR / "satsentinel").glob("seed*.json"))
seeds = [json.load(open(f)) for f in seed_files]
assert seeds, "run scripts/02 and 03 first"
N = {c: len(np.load(SCORES_DIR / f"lstm_seed{seeds[0]['seed']}" / f"{c}.npz")["error"]) for c in labels.chan_id}

def parts_for(intervals):
    return {c: channel_parts([tuple(x) for x in intervals[c]], GT[c], N[c]) for c in test_ch}

sat = {s["seed"]: parts_for(s["intervals"]["trimmed"]) for s in seeds}                       # SATSENTINEL (final variant)
ref = {v: {s["seed"]: parts_for(s["intervals"][v]) for s in seeds} for v in ("default", "tuned")}   # reference rows only
agg = lambda P, chans: aggregate([P[c] for c in chans])

nasa_file = RESULTS_DIR / "nasa_original_intervals.json"
nasa_parts = None
if nasa_file.exists():
    nasa_iv = json.load(open(nasa_file))
    missing = [c for c in test_ch if c not in nasa_iv]
    assert not missing, f"NASA original results are missing test channels: {missing}"
    nasa_parts = parts_for(nasa_iv)

rows = []
def add(name, per_seed_parts):
    vals = pd.DataFrame([agg(P, test_ch) for P in per_seed_parts])
    rows.append({"system": name, **{m: f"{vals[m].mean():.3f}" + (f" ± {vals[m].std():.3f}" if len(vals) > 1 else "") for m in MAIN_METRICS}})
if nasa_parts:
    add("NASA Telemanom (original code)", [nasa_parts])
else:
    rows.append({"system": "NASA Telemanom (original code)", **{m: "not run yet" for m in MAIN_METRICS}})
add(f"SATSENTINEL ({len(seeds)} seeds)", list(sat.values()))
add("reference only - our small LSTM + default NASA thresholding (NOT the NASA baseline)", list(ref["default"].values()))
add("reference only - our small LSTM + tuned NASA thresholding, no trimming", list(ref["tuned"].values()))
table = pd.DataFrame(rows); table.to_csv(RESULTS_DIR / "head_to_head.csv", index=False)
print(table.to_string(index=False))

if nasa_parts:
    rng = np.random.RandomState(0); B = 2000; deltas = {m: [] for m in MAIN_METRICS}
    for _ in range(B):                                   # paired bootstrap over test channels
        idx = [test_ch[i] for i in rng.choice(len(test_ch), len(test_ch))]
        a = aggregate([nasa_parts[c] for c in idx])
        b = pd.DataFrame([aggregate([P[c] for c in idx]) for P in sat.values()]).mean()
        for m in MAIN_METRICS:
            deltas[m].append(b[m] - a[m])
    out = []
    for m in MAIN_METRICS:
        d = np.array(deltas[m]); better = (d > 0) if m in HIGHER_BETTER else (d < 0)
        out.append({"metric": m, "delta_SATSENTINEL_minus_NASA": d.mean(), "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
                    "P(SATSENTINEL better)": better.mean(), "ci_excludes_0": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)})
    bt = pd.DataFrame(out); bt.to_csv(RESULTS_DIR / "head_to_head_bootstrap.csv", index=False)
    print("\nPaired bootstrap over the 61 test channels (SATSENTINEL seed-mean minus NASA):"); print(bt.round(3).to_string(index=False))
else:
    print("\nNASA original results not found -> no head-to-head claim possible yet. Run nasa_original/ first.")
