"""SATSENTINEL 3.0 / Phase 6: final comparison E1-E7 (+ matched controls), all metrics, paired bootstrap over test channels, ablation, targets.
Same test channels, same labels, same evaluation code (src/evaluate.py) for every system. Mean +- std over 3 seeds (NASA original: one deterministic run).
'Significantly' only if the 95% bootstrap interval of the difference excludes 0. Primary metric (declared in advance): F0.5."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import RESULTS_DIR, SCORES_DIR, SEEDS
from src.data import load_labels, get_intervals, split_channels
from src.evaluate import channel_parts, aggregate, MAIN_METRICS, HIGHER_BETTER

V3 = RESULTS_DIR / "v3"
labels = load_labels(); val_ch, test_ch = split_channels(labels); chans = labels.chan_id.tolist()
GT = {c: get_intervals(labels, c) for c in chans}
N = {c: len(np.load(SCORES_DIR / "lstm_seed0" / f"{c}.npz")["error"]) for c in chans}
parts = lambda iv: {c: channel_parts([tuple(x) for x in iv[c]], GT[c], N[c]) for c in test_ch}
J = lambda p: json.load(open(p))
fsel = J(V3 / "fusion" / "fusion_selection.json")

def pred_run(m, key): return [parts(J(V3 / "predictors" / f"{m}_seed{s}.json")["intervals"][key]) for s in SEEDS]
def fus_run(sysn): return [parts(J(V3 / "intervals" / f"{sysn}_seed{s}.json")["intervals"]) for s in SEEDS]

nasa = parts(J(RESULTS_DIR / "nasa_original_intervals.json"))
S = {  # name -> (description, [per-seed parts])
 "E1": ("Original LSTM-based SATSENTINEL (thresholding + trimming)", pred_run("lstm", "trimmed")),
 "E2": ("GRU predictor (same pipeline as E1)", pred_run("gru", "trimmed")),
 "E3": ("TCN predictor (same pipeline as E1)", pred_run("tcn", "trimmed")),
 "E4": ("Isolation Forest alone (fusion weight 0, predictor-error units, trimming on)", fus_run("E4")),
 "E5": (f"TCN + Isolation Forest, {fsel['E5_fusion_setting']} (no refinement)", fus_run("E5")),
 "E6": ("E5 + boundary refinement (trimming only if it helps on validation)", fus_run("E6")),
 "E7": ("Original NASA Telemanom", [nasa]),
 "E3c": ("Control: TCN alone on the fusion score path (weight 1, trimming on)", fus_run("E3c")),
 "E5R": (f"Recall-oriented operating point of E5 ({fsel['E5R_fusion_setting']})", fus_run("E5R")),
 "E6R": ("Recall-oriented operating point of E6", fus_run("E6R")),
 "A-E1": ("Ablation: LSTM, detection only (no trimming)", pred_run("lstm", "detected")),
 "A-E2": ("Ablation: GRU, detection only (no trimming)", pred_run("gru", "detected")),
 "A-E3": ("Ablation: TCN, detection only (no trimming)", pred_run("tcn", "detected")),
}
def row(P):
    df = pd.DataFrame([aggregate([p[c] for c in test_ch]) for p in P])
    return df.mean(), (df.std() if len(df) > 1 else df.iloc[0] * 0)   # one deterministic run -> no seed spread
means = {k: row(v[1]) for k, v in S.items()}
extra = ["strict_precision_iou0.5", "strict_recall_iou0.5", "strict_F0.5_iou0.1", "events_found", "events_total"]
rows = []
for k, (d, P) in S.items():
    m, sd = means[k]
    rows.append({"id": k, "system": d, **{x: m[x] for x in MAIN_METRICS + extra}, **{x + "_std": sd[x] for x in MAIN_METRICS}})
pd.DataFrame(rows).to_csv(V3 / "experiments.csv", index=False)

# ---- paired bootstrap over test channels (1000 resamples, seed-mean per resample) ----
rng = np.random.RandomState(0); B = 1000
idxs = [[test_ch[i] for i in rng.choice(len(test_ch), len(test_ch))] for _ in range(B)]
boot = {k: pd.DataFrame([pd.DataFrame([aggregate([p[c] for c in idx]) for p in v[1]]).mean() for idx in idxs]) for k, v in S.items()}
PAIRS = [("E2", "E1", "GRU vs LSTM predictor"), ("E3", "E1", "TCN vs LSTM predictor"), ("E4", "E3c", "Isolation Forest alone vs TCN alone (same score path)"),
         ("E5", "E3c", "FUSION EFFECT: fused vs TCN alone (same score path)"), ("E5", "E3", "Fused (detection only) vs TCN system E3"),
         ("E6", "E5", "REFINEMENT EFFECT: with vs without boundary refinement"), ("E3", "A-E3", "Trimming effect on TCN system"), ("E1", "A-E1", "Trimming effect on LSTM system"),
         ("E6", "E1", "Final fused system vs original SATSENTINEL"), ("E6R", "E1", "Recall-oriented final vs original SATSENTINEL"),
         ("E1", "E7", "Original SATSENTINEL vs NASA"), ("E3", "E7", "TCN system vs NASA"), ("E6", "E7", "Final fused system vs NASA"), ("E6R", "E7", "Recall-oriented final vs NASA")]
out = []
for a, b, desc in PAIRS:
    for m in MAIN_METRICS:
        d = (boot[a][m] - boot[b][m]).values; lo, hi = np.percentile(d, [2.5, 97.5]); good = m in HIGHER_BETTER
        v = ("significantly " + ("better" if (lo > 0) == good else "worse")) if (lo > 0 or hi < 0) else "no clear difference"
        out.append({"comparison": desc, "A": a, "B": b, "metric": m, "A_minus_B": means[a][0][m] - means[b][0][m], "ci_low": lo, "ci_high": hi, "verdict_for_A": v})
cmp = pd.DataFrame(out); cmp.to_csv(V3 / "comparisons_bootstrap.csv", index=False)

# ---- targets (declared research goals, not promised outcomes) ----
T = []
nasa_m = means["E7"][0]; e1 = means["E1"][0]
for k in ("E1", "E3", "E4", "E5", "E6", "E5R", "E6R"):
    m = means[k][0]
    T.append({"system": k, "recall": m["recall"], "beats_0.494": m["recall"] > 0.494, "reaches_0.704": m["recall"] >= 0.704,
              "precision": m["precision"], "precision_competitive(>= NASA-0.05)": m["precision"] >= nasa_m["precision"] - 0.05,
              "F0.5": m["F0.5"], "beats_0.766": m["F0.5"] > 0.766, "false_alarms": m["false_alarms"], "false_alarms_<=_E1": m["false_alarms"] <= e1["false_alarms"],
              "mean_iou": m["mean_iou"], "iou_beats_E1": m["mean_iou"] > e1["mean_iou"]})
pd.DataFrame(T).to_csv(V3 / "targets.csv", index=False)
json.dump({"nasa_precision": float(nasa_m["precision"]), "E1_false_alarms": float(e1["false_alarms"]), "E1_iou": float(e1["mean_iou"])}, open(V3 / "targets_reference.json", "w"))

# ---- markdown ----
f = lambda k, m: f"{means[k][0][m]:.3f} ± {means[k][1][m]:.3f}" if k != "E7" else f"{means[k][0][m]:.3f}"
L = ["# SATSENTINEL 3.0 - final comparison", "", f"{len(test_ch)} test channels, one evaluation code for all systems. Mean ± std over 3 seeds; paired bootstrap (1000 resamples over channels).", "",
     "| ID | System | Precision | Recall | F0.5 | Mean IoU | False alarms |", "|---|---|---|---|---|---|---|"]
for k, (d, _) in S.items():
    L.append(f"| {k} | {d} | {f(k,'precision')} | {f(k,'recall')} | {f(k,'F0.5')} | {f(k,'mean_iou')} | {f(k,'false_alarms')} |")
L += ["", "## Which component helped? (A minus B, 95% bootstrap interval)", "", "| Comparison | F0.5 | Recall | Precision | Mean IoU | False alarms |", "|---|---|---|---|---|---|"]
for a, b, desc in PAIRS:
    c = cmp[(cmp.A == a) & (cmp.B == b)].set_index("metric")
    cell = lambda m: f"{c.loc[m,'A_minus_B']:+.3f} [{c.loc[m,'ci_low']:+.3f}, {c.loc[m,'ci_high']:+.3f}] {'*' if c.loc[m,'verdict_for_A']!='no clear difference' else ''}"
    L.append(f"| {desc} ({a} vs {b}) | {cell('F0.5')} | {cell('recall')} | {cell('precision')} | {cell('mean_iou')} | {cell('false_alarms')} |")
L += ["", "`*` = the interval excludes 0 (a clear difference). Everything else is no clear difference.", ""]
open(V3 / "FINAL_V3.md", "w").write("\n".join(L)); print("\n".join(L))
print(pd.DataFrame(T).round(3).to_string())
