"""SATSENTINEL 4.0 / Experiment 1 - adaptive thresholding on the FROZEN TCN (same 3 trained seeds, same scores as 3.0).
  baseline   : NASA thresholding (27-point grid, exactly the 3.0 grid) on all 81 channels, cached per (seed, setting)   [resumable]
  adaptive   : the local-z adaptive detector (48 settings) on all 81 channels, cached
  evaluate   : 5-fold channel cross-validation (stratified by spacecraft, same folds for both): settings are chosen on 4 folds by pooled F0.5 and
               applied to the 5th. Out-of-fold results are reported for all 81 channels and for the 61 original test channels (comparable with 3.0).
Detection stage only (no boundary trimming), so it compares with A-E3 of 3.0."""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS, WINDOW
from src.data import load_labels, get_intervals, split_channels
from src.nasa_eval import telemanom_intervals, counts_nasa, prf_nasa
from src.pipeline import GRID_THR
from src.adaptive_threshold import local_z, detect, GRID
from src.metrics import overlap
from src.evaluate import channel_parts, aggregate, MAIN_METRICS, HIGHER_BETTER

V4 = RESULTS_DIR / "v4"; CACHE = V4 / "cache"
labels = load_labels(); val_ch, test_ch = split_channels(labels); chans = labels.chan_id.tolist()
GT = {c: get_intervals(labels, c) for c in chans}; SC = dict(zip(labels.chan_id, labels.spacecraft))
N = {c: len(np.load(SCORES_DIR / "tcn_seed0" / f"{c}.npz")["error"]) for c in chans}
tup = lambda d: {c: [tuple(x) for x in v] for c, v in d.items()}


def baseline(budget):
    t0 = time.time()
    for s in SEEDS:
        f = CACHE / f"tm_seed{s}.json"; D = json.load(open(f)) if f.exists() else {}
        pred = {c: np.load(SCORES_DIR / f"tcn_seed{s}" / f"{c}.npz")["pred"] for c in chans}
        for i, ov in enumerate(GRID_THR):
            D.setdefault(str(i), {})
            for c in chans:
                if c in D[str(i)]:
                    continue
                if time.time() - t0 > budget:
                    json.dump(D, open(f, "w")); print("budget reached - run again", flush=True); return
                D[str(i)][c] = telemanom_intervals(c, pred[c], WINDOW, **ov)
            json.dump(D, open(f, "w"))
        print(f"seed {s} baseline complete ({time.time()-t0:.0f}s)", flush=True)
    print("BASELINE DONE", flush=True)


def adaptive():
    for s in SEEDS:
        D = {str(j): {} for j in range(len(GRID))}
        for c in chans:
            err = np.load(SCORES_DIR / f"tcn_seed{s}" / f"{c}.npz")["error"]; zc = {}
            for j, g in enumerate(GRID):
                if (g["span"], g["B"]) not in zc:
                    zc[(g["span"], g["B"])] = local_z(err, g["span"], g["B"])
                z, es = zc[(g["span"], g["B"])]
                D[str(j)][c] = detect(z, es, g["k_hi"], g["k_lo"])
        json.dump(D, open(CACHE / f"ad_seed{s}.json", "w")); print("adaptive seed", s, "done", flush=True)


def folds(k=5):
    rng = np.random.RandomState(0); f = {}
    for sc in sorted(set(SC.values())):
        cs = [c for c in chans if SC[c] == sc]; rng.shuffle(cs)
        for i, c in enumerate(cs):
            f[c] = i % k
    return f


def pooled(D, i, cs):
    return prf_nasa([counts_nasa(GT[c], [tuple(x) for x in D[str(i)][c]]) for c in cs])


def oof(D, n_cfg, fold):
    """per fold: pick the setting with the best pooled F0.5 on the other folds (first best wins), apply to the held-out fold."""
    out, picks = {}, {}
    for k in range(5):
        tr = [c for c in chans if fold[c] != k]; te = [c for c in chans if fold[c] == k]
        best, bf = 0, -1
        for i in range(n_cfg):
            f05 = pooled(D, i, tr)[2]
            if f05 > bf:
                best, bf = i, f05
        picks[k] = best
        for c in te:
            out[c] = [tuple(x) for x in D[str(best)][c]]
    return out, picks


def evaluate():
    fold = folds(); rows, OOF, picks = [], {}, {}
    diag = pd.read_csv(V4 / "miss_diagnosis_events.csv")
    for s in SEEDS:
        TM = json.load(open(CACHE / f"tm_seed{s}.json")); AD = json.load(open(CACHE / f"ad_seed{s}.json"))
        OOF[("base", s)], picks[("base", s)] = oof(TM, len(GRID_THR), fold)
        OOF[("adapt", s)], picks[("adapt", s)] = oof(AD, len(GRID), fold)
    parts = {k: {c: channel_parts(v[c], GT[c], N[c]) for c in chans} for k, v in OOF.items()}
    sets = {"all 81 channels": chans, "61 test channels": test_ch, "20 validation channels": val_ch}
    table = []
    for name, cs in sets.items():
        for sysn in ("base", "adapt"):
            df = pd.DataFrame([aggregate([parts[(sysn, s)][c] for c in cs]) for s in SEEDS])
            m, sd = df.mean(), df.std()
            table.append({"channels": name, "system": "NASA thresholding (3.0 method)" if sysn == "base" else "Adaptive local-z thresholding", **{k: m[k] for k in ("precision", "recall", "F0.5", "mean_iou", "false_alarms", "events_found", "events_total")},
                          **{k + "_std": sd[k] for k in ("precision", "recall", "F0.5", "false_alarms")}})
    T = pd.DataFrame(table); T.to_csv(V4 / "exp1_results.csv", index=False)
    pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
    # --- paired bootstrap over channels, adaptive minus baseline ---
    rng = np.random.RandomState(1); B = 1000; out = []
    for name in ("all 81 channels", "61 test channels"):
        cs = sets[name]; idx = [[cs[i] for i in rng.choice(len(cs), len(cs))] for _ in range(B)]
        boot = {sysn: pd.DataFrame([pd.DataFrame([aggregate([parts[(sysn, s)][c] for c in ii]) for s in SEEDS]).mean() for ii in idx]) for sysn in ("base", "adapt")}
        for m in ("recall", "precision", "F0.5", "false_alarms", "mean_iou"):
            d = (boot["adapt"][m] - boot["base"][m]).values; lo, hi = np.percentile(d, [2.5, 97.5])
            out.append({"channels": name, "metric": m, "adaptive_minus_baseline": d.mean(), "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)})
    Bt = pd.DataFrame(out); Bt.to_csv(V4 / "exp1_bootstrap.csv", index=False); print("\nPaired bootstrap (adaptive - NASA thresholding):\n", Bt.round(3).to_string(index=False))
    # --- recovery: events with a STRONG TCN signal that NASA thresholding missed ---
    rec = []
    for s in SEEDS:
        for c in chans:
            for k, g in enumerate(GT[c]):
                fb = any(overlap(g, p) > 0 for p in OOF[("base", s)][c]); fa = any(overlap(g, p) > 0 for p in OOF[("adapt", s)][c])
                sig = diag[(diag.chan == c) & (diag.seed == s) & (diag.event == k)].tcn_signal.iloc[0]
                rec.append({"seed": s, "chan": c, "set": "test" if c in test_ch else "validation", "signal": sig, "base_found": fb, "adapt_found": fa})
    R = pd.DataFrame(rec); R.to_csv(V4 / "exp1_event_level.csv", index=False)
    print("\nEVENT LEVEL (per seed, all 81 channels): found by NASA thresholding vs adaptive, by strength of the TCN's own error signal")
    g = R.groupby("signal").agg(events=("base_found", lambda v: len(v) / 3), base_found=("base_found", lambda v: v.sum() / 3), adaptive_found=("adapt_found", lambda v: v.sum() / 3))
    g["recovered_(missed_by_base,found_by_adaptive)"] = R[(~R.base_found) & R.adapt_found].groupby("signal").size() / 3
    g["lost_(found_by_base,missed_by_adaptive)"] = R[R.base_found & ~R.adapt_found].groupby("signal").size() / 3
    print(g.fillna(0).round(1).to_string())
    # --- operating curves: recall at a false-alarm budget (descriptive, pooled over all 81 channels, per seed) ---
    cur = []
    for s in SEEDS:
        for fam, D, n in (("NASA thresholding", json.load(open(CACHE / f"tm_seed{s}.json")), len(GRID_THR)), ("Adaptive local-z", json.load(open(CACHE / f"ad_seed{s}.json")), len(GRID))):
            for i in range(n):
                P, Rc, F, tp, fp, fn = pooled(D, i, chans); cur.append({"family": fam, "seed": s, "setting": i, "recall": Rc, "precision": P, "false_alarms": fp, "F0.5": F})
    C = pd.DataFrame(cur); C.to_csv(V4 / "exp1_all_settings.csv", index=False)
    print("\nBEST RECALL AT A FALSE-ALARM BUDGET (all 81 channels, best setting under the budget, mean of 3 seeds; descriptive, not cross-validated)")
    bud = [5, 10, 15, 20, 30, 50]; res = {}
    for fam in C.family.unique():
        res[fam] = [np.mean([C[(C.family == fam) & (C.seed == s) & (C.false_alarms <= b)].recall.max() for s in SEEDS]) for b in bud]
    print(pd.DataFrame(res, index=[f"FA<={b}" for b in bud]).round(3).T.to_string())
    json.dump({f"{k[0]}_seed{k[1]}": {str(a): b for a, b in v.items()} for k, v in picks.items()}, open(V4 / "exp1_fold_choices.json", "w"))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "baseline":
        baseline(float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 250)
    elif c == "adaptive":
        adaptive()
    else:
        evaluate()
