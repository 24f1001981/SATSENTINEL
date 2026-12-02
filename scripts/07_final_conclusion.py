"""Final conclusion table: NASA (original code) vs SATSENTINEL v1 (earlier selection) vs SATSENTINEL v2 (final recall experiment).
Same 61 test channels, same evaluation code, paired bootstrap over channels (2000 resamples, seed-mean vs NASA).
Verdict per metric: 'significantly better/worse' only if the 95% interval excludes 0; otherwise 'no clear difference'.
Primary metric (declared in advance): F0.5. All other metrics are secondary."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import RESULTS_DIR, SCORES_DIR
from src.data import load_labels, get_intervals, split_channels
from src.evaluate import channel_parts, aggregate, MAIN_METRICS, HIGHER_BETTER

labels = load_labels(); val_ch, test_ch = split_channels(labels)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
N = {c: len(np.load(SCORES_DIR / "lstm_seed0" / f"{c}.npz")["error"]) for c in labels.chan_id}
parts = lambda iv: {c: channel_parts([tuple(x) for x in iv[c]], GT[c], N[c]) for c in test_ch}

nasa = parts(json.load(open(RESULTS_DIR / "nasa_original_intervals.json")))
v1 = [parts(json.load(open(RESULTS_DIR / "satsentinel" / f"seed{s}.json"))["intervals"]["trimmed"]) for s in (0, 1, 2)]
v2_json = [json.load(open(RESULTS_DIR / "final_experiment" / f"seed{s}.json")) for s in (0, 1, 2)]
v2 = [parts(d["intervals"]["trimmed"]) for d in v2_json]
systems = {"SATSENTINEL v1 (earlier, F0.5-selected)": v1, "SATSENTINEL v2 (final, recall-oriented)": v2}

def row(P_list):
    df = pd.DataFrame([aggregate([P[c] for c in test_ch]) for P in P_list])
    return df[MAIN_METRICS].mean(), (df[MAIN_METRICS].std() if len(df) > 1 else df[MAIN_METRICS] * 0)

rng = np.random.RandomState(0); B = 2000
idxs = [[test_ch[i] for i in rng.choice(len(test_ch), len(test_ch))] for _ in range(B)]
nasa_boot = [aggregate([nasa[c] for c in idx]) for idx in idxs]
verdicts, boots = {}, {}
for name, plist in systems.items():
    sat_boot = [pd.DataFrame([aggregate([P[c] for c in idx]) for P in plist]).mean() for idx in idxs]
    boots[name] = {m: np.array([sat_boot[b][m] - nasa_boot[b][m] for b in range(B)]) for m in MAIN_METRICS}

nasa_m, _ = row([nasa]); out = []
for m in MAIN_METRICS:
    r = {"metric": m, "NASA (original)": f"{nasa_m[m]:.3f}"}
    for name, plist in systems.items():
        mean, sd = row(plist); d = boots[name][m]; lo, hi = np.percentile(d, [2.5, 97.5])
        good = m in HIGHER_BETTER
        if lo > 0 or hi < 0:
            v = "SATSENTINEL significantly " + ("better" if (lo > 0) == good else "worse")
        else:
            v = "no clear difference (" + ("SATSENTINEL ahead" if (d.mean() > 0) == good else "NASA ahead") + " on average)"
        r[name] = f"{mean[m]:.3f} ± {sd[m]:.3f}"
        r[f"{name} | change vs NASA [95% CI]"] = f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
        r[f"{name} | verdict"] = v
    out.append(r)
table = pd.DataFrame(out); table.to_csv(RESULTS_DIR / "FINAL_CONCLUSION.csv", index=False)

lines = ["# FINAL CONCLUSION - NASA Telemanom (original code) vs SATSENTINEL", "",
         f"Same {len(test_ch)} test channels, same labels, same evaluation code. SATSENTINEL = mean ± std over 3 seeds. Paired bootstrap over channels (2000 resamples).",
         "Verdict uses the 95% interval of (SATSENTINEL - NASA): 'significantly' only if it excludes 0. Primary metric: F0.5 (declared in advance).", ""]
for name in systems:
    lines += [f"## {name}", "", "| Metric | NASA | SATSENTINEL | Change vs NASA [95% CI] | Verdict |", "|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| {r['metric']} | {r['NASA (original)']} | {r[name]} | {r[name + ' | change vs NASA [95% CI]']} | {r[name + ' | verdict']} |")
    p_gt0 = (boots[name]["F0.5"] > 0).mean()
    lines += ["", f"F0.5: P(SATSENTINEL > NASA) in the bootstrap = {p_gt0:.2f}.", ""]
v2c = [d["chosen"] for d in v2_json]
lines += ["## What the final experiment selected (validation only)", "",
          "| Seed | Rule outcome | p | error_buffer | smoothing_perc | Val P | Val R | Val F0.5 |", "|---|---|---|---|---|---|---|---|"]
for d in v2_json:
    c = d["chosen"]; lines.append(f"| {d['seed']} | {d['rule']} | {c['p']} | {c['error_buffer']} | {c['smoothing_perc']} | {c['val_precision']:.3f} | {c['val_recall']:.3f} | {c['val_F0.5']:.3f} |")
lines += ["", f"Floor used (NASA original F0.5 on the 20 validation channels): {v2_json[0]['floor']:.3f}."]
open(RESULTS_DIR / "FINAL_CONCLUSION.md", "w").write("\n".join(lines))
print("\n".join(lines))
