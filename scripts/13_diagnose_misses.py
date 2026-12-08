"""SATSENTINEL 4.0 / step 0: WHY does the TCN system miss true anomaly intervals?  (diagnosis only - nothing is tuned here)
For every true anomaly event (validation and test channels, 3 seeds) of the TCN system (E3 detection stage) we ask, in this order:
  found?  -> if missed:
  1. did the predictor SEE it?   peak of the smoothed TCN error inside the event vs the channel's normal (non-anomalous) error:
        'no signal'   : event peak below the 99th percentile of normal-region error  (nothing a threshold could use)
        'weak signal' : above that, but below the 99.9th pct
        'strong signal but not flagged' : above the 99.9th percentile -> lost by thresholding / pruning / guards
  2. did the Isolation Forest see it independently? (same percentile test on its score)
  Also: event length, position, class (point/contextual), spacecraft, and how many true events share the channel.
Only VALIDATION-channel findings are allowed to drive design decisions; test-channel numbers are reported to describe the current system."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS, WINDOW
from src.data import load_labels, get_intervals, split_channels
from src.detection import make_score
from src.metrics import overlap

labels = load_labels(); val_ch, test_ch = split_channels(labels); chans = labels.chan_id.tolist()
GT = {c: get_intervals(labels, c) for c in chans}
cls = {c: [w.strip() for w in str(v).strip("[]").replace("'", "").split(",")] for c, v in zip(labels.chan_id, labels["class"])}
sc = dict(zip(labels.chan_id, labels.spacecraft))
det = {s: json.load(open(RESULTS_DIR / "v3" / "predictors" / f"tcn_seed{s}.json"))["intervals"]["detected"] for s in SEEDS}

def pcts(score, ivs):
    m = np.ones(len(score), bool); m[:WINDOW] = False
    for a, b in ivs: m[max(0, a - 50):b + 51] = False                 # normal region = away from any labelled event (50-sample margin)
    return np.percentile(score[m], [99, 99.9]), score

rows = []
for c in chans:
    e = make_score(np.load(SCORES_DIR / "tcn_seed0" / f"{c}.npz")["error"], "center", 21)
    for s in SEEDS:
        err = make_score(np.load(SCORES_DIR / f"tcn_seed{s}" / f"{c}.npz")["error"], "center", 21)
        ifs = make_score(np.load(SCORES_DIR / f"iforest_seed{s}" / f"{c}.npz")["score"], "center", 21)
        (e99, e999), _ = pcts(err, GT[c]); (i99, i999), _ = pcts(ifs, GT[c])
        for k, (a, b) in enumerate(GT[c]):
            found = any(overlap((a, b), tuple(p)) > 0 for p in det[s][c])
            pk, ipk = err[a:b + 1].max(), ifs[a:b + 1].max()
            band = lambda v, p99, p999: "strong" if v > p999 else "weak" if v > p99 else "none"
            rows.append({"chan": c, "set": "validation" if c in val_ch else "test", "spacecraft": sc[c], "seed": s, "event": k, "n_events_in_channel": len(GT[c]),
                         "class": cls[c][k], "start": a, "length": b - a + 1, "rel_pos": a / len(err), "found": found,
                         "tcn_signal": band(pk, e99, e999), "if_signal": band(ipk, i99, i999), "tcn_peak_over_p99": pk / max(e99, 1e-12)})
d = pd.DataFrame(rows); d.to_csv(RESULTS_DIR / "v4" / "miss_diagnosis_events.csv", index=False)
pd.set_option("display.width", 200)
for st in ("validation", "test"):
    x = d[d.set == st]; n = x.groupby("seed").size().iloc[0]
    print(f"\n===== {st.upper()} : {n} true events, TCN detection stage (E3 before trimming), mean over 3 seeds =====")
    print(f"found {x.found.mean()*n:.1f}/{n}   missed {(1-x.found.mean())*n:.1f}")
    m = x[~x.found]
    t = pd.crosstab(m.tcn_signal, m.if_signal) / 3
    print("MISSED events by evidence (rows = TCN signal inside the event, cols = Isolation-Forest signal), events per seed:\n", t.round(1).to_string())
    print("\nrecall by event length:"); x2 = x.assign(len_bin=pd.cut(x.length, [0, 30, 100, 300, 1e9], labels=["<=30", "31-100", "101-300", ">300"]))
    print(x2.groupby("len_bin", observed=True).agg(events=("found", lambda v: len(v)//3), recall=("found", "mean")).round(2).T.to_string())
    print("\nrecall by class:", x.groupby("class").found.agg(["mean", lambda v: len(v)//3]).round(2).to_dict("index"))
    print("recall by spacecraft:", x.groupby("spacecraft").found.agg(["mean", lambda v: len(v)//3]).round(2).to_dict("index"))
    print("recall by #events in channel (1 vs 2+):", x.assign(multi=x.n_events_in_channel > 1).groupby("multi").found.agg(["mean", lambda v: len(v)//3]).round(2).to_dict("index"))
    print("signal band of ALL events -> recall:", x.groupby("tcn_signal").found.agg(["mean", lambda v: len(v)//3]).round(2).to_dict("index"))
