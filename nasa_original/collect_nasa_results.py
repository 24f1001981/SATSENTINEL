"""Read the result CSV of the ORIGINAL run (<repo>/results/<run_id>.csv) and
 - save per-channel predicted intervals -> results/nasa_original_intervals.json (used by scripts/04)
 - report NASA's own evaluation (82 rows, from its logged TP/FP/FN), recompute it with OUR evaluation code and check they agree
 - compute standard F0.5 several ways (pooled counts, macro-average of per-channel F0.5) to investigate the README's 0.71.
  python nasa_original/collect_nasa_results.py --results /path/to/telemanom/results/<run_id>.csv [more csvs ...]"""
import argparse, ast, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.nasa_eval import counts_nasa, prf_nasa, fbeta

ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True, nargs="+", help="one or more result CSVs of the original run (chunks are concatenated)"); a = ap.parse_args()
df = pd.concat([pd.read_csv(f) for f in a.results], ignore_index=True)

def seqs(cell):
    nums = [int(x) for x in re.findall(r"\d+", str(cell))]
    return list(zip(nums[0::2], nums[1::2]))
df["pred"] = [sorted(seqs(t) + seqs(f)) for t, f in zip(df.tp_sequences, df.fp_sequences)]   # predicted = overlapping + non-overlapping
df["gt"] = df.anomaly_sequences.apply(ast.literal_eval)

# 1) evaluation parity: NASA's logged TP/FP/FN vs our counts_nasa on the same predictions
mism = 0
for r in df.itertuples():
    c = counts_nasa(r.gt, r.pred)
    if (c["tp"], c["fp"], c["fn"]) != (r.true_positives, r.false_positives, r.false_negatives):
        mism += 1; print("MISMATCH", r.chan_id, c, (r.true_positives, r.false_positives, r.false_negatives))
print(f"evaluation parity (our counts vs NASA's logged counts): {len(df) - mism}/{len(df)} rows identical")

# 2) NASA protocol numbers on all rows
out = []
for name, sub in [("ALL", df), ("SMAP", df[df.spacecraft == "SMAP"]), ("MSL", df[df.spacecraft == "MSL"])]:
    p, r, f, tp, fp, fn = prf_nasa([{"tp": x.true_positives, "fp": x.false_positives, "fn": x.false_negatives} for x in sub.itertuples()])
    per = [fbeta(*(lambda t, f_, n: (t / (t + f_) if t + f_ else 0, t / (t + n) if t + n else 0))(x.true_positives, x.false_positives, x.false_negatives), 0.5) for x in sub.itertuples()]
    out.append({"subset": name, "precision": p, "recall": r, "F0.5_pooled_counts": f, "F0.5_macro_per_channel": float(np.mean(per)), "TP": tp, "FP": fp, "FN": fn})
res = pd.DataFrame(out); print(res.round(3).to_string(index=False)); res.to_csv(ROOT / "results" / "nasa_original_protocol.csv", index=False)

# 3) intervals for the head-to-head (first row per channel; P-2 appears twice in NASA's csv)
first = df.drop_duplicates("chan_id", keep="first")
json.dump({r.chan_id: [list(x) for x in r.pred] for r in first.itertuples()}, open(ROOT / "results" / "nasa_original_intervals.json", "w"))
print("saved results/nasa_original_intervals.json for", len(first), "channels")
