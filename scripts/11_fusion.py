"""SATSENTINEL 3.0 / Phases 4-5 + experiments E4-E6.
  python scripts/11_fusion.py grid [--budget 250]   validation search (resumable): 11 fusion settings x 6 thresholding settings x 3 seeds, 20 validation channels only
  python scripts/11_fusion.py final                 choose settings on validation, apply to all channels, test refinement, write intervals of every system
All fused scores are mapped back to the predictor's error units (src/fusion.py:to_error_units) - the first, unit-free version of this path
lost the original scale guards and is kept in results/v3/*_unitfree_path for transparency.
Predictor = the one chosen in scripts/09 (results/v3/predictor_selection.json). Reduced thresholding grid (p in {.13,.25} x buffer in {20,50,100},
smoothing .05) so 66 searches per seed fit in the compute budget; this limits, not helps, the fused system versus the 27-point grid of E1-E3."""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS, WINDOW
from src.data import load_labels, get_intervals, split_channels
from src.nasa_eval import telemanom_intervals_from_score, counts_nasa, prf_nasa
from src.fusion import normalise, fuse, to_error_units, FUSION_GRID, fusion_name
from src.pipeline import threshold_grid_on_val, thr_keys, tune_refinement

V3 = RESULTS_DIR / "v3"; FD = V3 / "fusion"
labels = load_labels(); val_ch, test_ch = split_channels(labels); chans = labels.chan_id.tolist()
GT = {c: get_intervals(labels, c) for c in chans}
PRED = json.load(open(V3 / "predictor_selection.json"))["selected"]
GRID6 = [dict(p=p, error_buffer=b, smoothing_perc=0.05) for p in (0.13, 0.25) for b in (20, 50, 100)]
_z = {}


def zs(seed):
    if seed not in _z:
        pp = {c: normalise(np.load(SCORES_DIR / f"{PRED}_seed{seed}" / f"{c}.npz")["error"], return_params=True) for c in chans}
        zp = {c: pp[c][0] for c in chans}; par = {c: pp[c][1:] for c in chans}
        zi = {c: normalise(np.load(SCORES_DIR / f"iforest_seed{seed}" / f"{c}.npz")["score"]) for c in chans}
        _z[seed] = (zp, zi, par)
    return _z[seed]


def score(seed, c, w, g):
    zp, zi, par = zs(seed); return to_error_units(fuse(zp[c], zi[c], w, g), *par[c])


def grid(budget):
    t0 = time.time()
    for seed in SEEDS:
        f = FD / f"val_grid_seed{seed}.json"; G = json.load(open(f)) if f.exists() else {}
        for w, g in FUSION_GRID:
            name = fusion_name(w, g); G.setdefault(name, [])
            sc = {c: score(seed, c, w, g) for c in val_ch}
            while len(G[name]) < len(GRID6):
                if time.time() - t0 > budget:
                    json.dump(G, open(f, "w")); print("budget reached - run again", flush=True); return
                ov = GRID6[len(G[name])]
                G[name] += threshold_grid_on_val(lambda c, **o: telemanom_intervals_from_score(c, sc[c], WINDOW, **o), val_ch, GT, [ov])
                json.dump(G, open(f, "w"))
        print(f"seed {seed} grid complete ({time.time()-t0:.0f}s)", flush=True)
    print("GRID DONE", flush=True)


def pick(G_by_seed, name):
    """per seed: best validation F0.5 over thresholds (ties: higher recall, fewer FP, earlier). returns list of rows"""
    out = []
    for G in G_by_seed:
        out.append(sorted(G[name], key=lambda r: (-round(r["val_F0.5"], 9), -r["val_recall"], r["val_FP"]))[0])
    return out


def final():
    G = [json.load(open(FD / f"val_grid_seed{s}.json")) for s in SEEDS]
    names = [fusion_name(w, g) for w, g in FUSION_GRID]; pars = dict(zip(names, FUSION_GRID))
    # NASA original validation F0.5 = floor of the recall-oriented rule (same rule as scripts/06)
    nasa = json.load(open(RESULTS_DIR / "nasa_original_intervals.json"))
    floor = prf_nasa([counts_nasa(GT[c], [tuple(x) for x in nasa[c]]) for c in val_ch])[2]
    summary = {n: {"mean_val_F0.5": float(np.mean([r["val_F0.5"] for r in pick(G, n)])), "mean_val_recall": float(np.mean([r["val_recall"] for r in pick(G, n)])),
                   "mean_val_FP": float(np.mean([r["val_FP"] for r in pick(G, n)])), "mean_val_precision": float(np.mean([r["val_precision"] for r in pick(G, n)]))} for n in names}
    mixed = [n for n in names if 0 < pars[n][0] < 1]            # E5 must be a real fusion, not an endpoint
    best = sorted(mixed, key=lambda n: (-round(summary[n]["mean_val_F0.5"], 9), -summary[n]["mean_val_recall"], summary[n]["mean_val_FP"]))[0]
    def recall_rule(n):   # highest val recall with val F0.5 >= floor, averaged over seeds (a seed with no feasible point -> -1)
        v = []
        for g_ in G:
            ok = [r for r in g_[n] if r["val_F0.5"] >= floor]
            v.append(max(r["val_recall"] for r in ok) if ok else -1)
        return float(np.mean(v))
    rec = {n: recall_rule(n) for n in mixed}
    best_r = sorted(mixed, key=lambda n: (-rec[n], -summary[n]["mean_val_F0.5"]))[0]
    sel = {"predictor": PRED, "val_floor_F0.5_nasa": floor, "per_setting_validation": summary, "recall_rule_value": rec,
           "E5_fusion_setting": best, "E5R_fusion_setting": best_r}
    # ---- build every system's intervals, per seed ----
    def build(seed, name, mode):
        w, g = pars[name]; rows = G[seed][name]
        if mode == "f05":
            r = sorted(rows, key=lambda r: (-round(r["val_F0.5"], 9), -r["val_recall"], r["val_FP"]))[0]
        else:
            ok = [r for r in rows if r["val_F0.5"] >= floor] or rows
            r = sorted(ok, key=lambda r: (-r["val_recall"], -r["val_F0.5"], r["val_FP"]))[0]
        sc = {c: score(seed, c, w, g) for c in chans}
        det = {c: telemanom_intervals_from_score(c, sc[c], WINDOW, **thr_keys(r)) for c in chans}
        return sc, det, thr_keys(r), r
    N = {c: len(np.load(SCORES_DIR / "lstm_seed0" / f"{c}.npz")["error"]) for c in chans}
    systems = {"E4": ("w=0.00, static", "f05", True), "E3c": ("w=1.00, static", "f05", True), "E5": (best, "f05", False), "E6": (best, "f05", None),
               "E5R": (best_r, "rec", False), "E6R": (best_r, "rec", None)}   # True = original always-on trimming, None = refinement only if it helps on validation
    json.dump(sel, open(FD / "fusion_selection.json", "w"), indent=1, default=float)
    cache = {}
    for sysname, (name, mode, trim) in systems.items():
        for seed in SEEDS:
            if (V3 / "intervals" / f"{sysname}_seed{seed}.json").exists():
                continue
            key = (seed, name, mode)
            if key not in cache:
                cache[key] = build(seed, name, mode)
            sc, det, thr, row = cache[key]
            if trim is False:
                iv, ts, vi, vo = det, None, None, None
            else:
                ts, vi, vo, iv = tune_refinement(det, sc, chans, val_ch, GT, N, allow_off=(trim is None))
            json.dump({"system": sysname, "seed": seed, "fusion_setting": name, "threshold_settings": thr, "val_F0.5": row["val_F0.5"], "val_recall": row["val_recall"],
                       "trim_settings": ts, "val_iou_trimmed_best": vi, "val_iou_untrimmed": vo, "refinement_on": ts is not None,
                       "intervals": {c: [tuple(map(int, x)) for x in iv[c]] for c in chans}}, open(V3 / "intervals" / f"{sysname}_seed{seed}.json", "w"))
        print(sysname, name, "done", flush=True)
    json.dump(sel, open(FD / "fusion_selection.json", "w"), indent=1, default=float)
    print(json.dumps({k: sel[k] for k in ("predictor", "val_floor_F0.5_nasa", "E5_fusion_setting", "E5R_fusion_setting")}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        grid(float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 250)
    else:
        final()
