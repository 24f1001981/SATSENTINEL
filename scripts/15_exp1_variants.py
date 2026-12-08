"""Experiment 1, repair round (pre-specified): V1 local median/MAD, V2 global median/MAD (control), V3 lower-quartile local baseline, all on the SAME wider
grid, SAME 5-fold channel cross-validation, SAME frozen TCN. Every variant tried is reported. Baseline = NASA thresholding (cache from script 14)."""
import sys, json, importlib.util; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS, WINDOW
from src.adaptive_threshold import local_z, detect, GRID2
spec = importlib.util.spec_from_file_location("e1", "scripts/14_exp1_adaptive_threshold.py"); e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
from src.evaluate import aggregate
chans, test_ch, val_ch, GT, N, CACHE, V4 = e1.chans, e1.test_ch, e1.val_ch, e1.GT, e1.N, e1.CACHE, e1.V4
MODES = {"V1 local median/MAD": "local", "V2 global median/MAD (control)": "global", "V3 local lower-quartile baseline": "lowerhalf"}


def build():
    for tag, mode in MODES.items():
        for s in SEEDS:
            f = CACHE / f"ad2_{mode}_seed{s}.json"
            if f.exists():
                continue
            D = {str(j): {} for j in range(len(GRID2))}
            for c in chans:
                err = np.load(SCORES_DIR / f"tcn_seed{s}" / f"{c}.npz")["error"]; zc = {}
                for j, g in enumerate(GRID2):
                    k = (g["span"], g["B"])
                    if k not in zc:
                        zc[k] = local_z(err, g["span"], g["B"], mode)
                    D[str(j)][c] = detect(*zc[k], g["k_hi"], g["k_lo"])
            json.dump(D, open(f, "w")); print("built", mode, "seed", s, flush=True)


def evaluate():
    fold = e1.folds(); OOF, picks = {}, {}
    for s in SEEDS:
        TM = json.load(open(CACHE / f"tm_seed{s}.json")); OOF[("NASA thresholding (3.0 method)", s)], _ = e1.oof(TM, len(e1.GRID_THR), fold)
        for tag, mode in MODES.items():
            AD = json.load(open(CACHE / f"ad2_{mode}_seed{s}.json")); OOF[(tag, s)], picks[(tag, s)] = e1.oof(AD, len(GRID2), fold)
    systems = ["NASA thresholding (3.0 method)"] + list(MODES)
    parts = {k: {c: e1.channel_parts(v[c], GT[c], N[c]) for c in chans} for k, v in OOF.items()}
    rows = []
    for name, cs in (("all 81 channels", chans), ("61 test channels", test_ch)):
        for sy in systems:
            df = pd.DataFrame([aggregate([parts[(sy, s)][c] for c in cs]) for s in SEEDS]); m = df.mean()
            rows.append({"channels": name, "system": sy, **{k: m[k] for k in ("precision", "recall", "F0.5", "mean_iou", "false_alarms", "events_found")}})
    T = pd.DataFrame(rows); T.to_csv(V4 / "exp1_variants_results.csv", index=False); pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
    rng = np.random.RandomState(2); B = 1000; idx = [[chans[i] for i in rng.choice(len(chans), len(chans))] for _ in range(B)]
    boot = {sy: pd.DataFrame([pd.DataFrame([aggregate([parts[(sy, s)][c] for c in ii]) for s in SEEDS]).mean() for ii in idx]) for sy in systems}
    print("\nPaired bootstrap vs NASA thresholding, all 81 channels (difference [95% interval]):"); brow = []
    for sy in systems[1:]:
        print(" ", sy)
        for m in ("recall", "precision", "F0.5", "false_alarms"):
            d = (boot[sy][m] - boot[systems[0]][m]).values; lo, hi = np.percentile(d, [2.5, 97.5]); print(f"     {m:13s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {'*' if lo > 0 or hi < 0 else ''}")
            brow.append({"system": sy, "metric": m, "diff_vs_nasa_thresholding": d.mean(), "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)})
    pd.DataFrame(brow).to_csv(V4 / "exp1_variants_bootstrap.csv", index=False)
    print("\nCV-chosen settings (span, B, k_hi, k_lo) per fold, seed 0:")
    for tag in MODES:
        print(" ", tag, [(GRID2[i]["span"], GRID2[i]["B"], GRID2[i]["k_hi"], GRID2[i]["k_lo"]) for i in picks[(tag, 0)].values()])
    cur = []
    for s in SEEDS:
        for fam, f, n in [("NASA thresholding", CACHE / f"tm_seed{s}.json", len(e1.GRID_THR))] + [(t, CACHE / f"ad2_{m}_seed{s}.json", len(GRID2)) for t, m in MODES.items()]:
            D = json.load(open(f))
            for i in range(n):
                P, R, F, tp, fp, fn = e1.pooled(D, i, chans); cur.append({"family": fam, "seed": s, "recall": R, "false_alarms": fp})
    C = pd.DataFrame(cur); bud = [5, 10, 15, 20, 30, 50]
    pd.DataFrame({fam: [np.mean([C[(C.family == fam) & (C.seed == s) & (C.false_alarms <= b)].recall.max() for s in SEEDS]) for b in bud] for fam in C.family.unique()}, index=[f"FA<={b}" for b in bud]).to_csv(V4 / "exp1_recall_at_fa_budget.csv")
    print("\nBEST RECALL AT A FALSE-ALARM BUDGET (all 81 channels, descriptive, mean of 3 seeds)")
    print(pd.DataFrame({fam: [np.mean([C[(C.family == fam) & (C.seed == s) & (C.false_alarms <= b)].recall.max() for s in SEEDS]) for b in bud] for fam in C.family.unique()}, index=[f"FA<={b}" for b in bud]).round(3).T.to_string())


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else evaluate()
