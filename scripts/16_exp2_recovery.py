"""SATSENTINEL 4.0 / final experiment: narrowly gated recovery.  Compares exactly TWO systems on the frozen TCN:
  BASELINE : TCN -> NASA thresholding -> pruning -> detected intervals   (settings chosen by 5-fold channel CV, as in Experiment 1)
  IMPROVED : BASELINE + recovery, applied ONLY to channels where the baseline flagged nothing, adding AT MOST ONE interval per channel:
             candidate = strongest region of the TCN error (robust global z of the EWMA-smoothed error, run of z > 2, peak z >= K_TCN, peak error >= 0.05, length >= 10)
             accepted only if the Isolation Forest independently confirms it: its robust z within the candidate (+-50 samples) reaches >= K_IF.
  Recovery settings (K_TCN in {4,6,8,12} x K_IF in {2,4,6}) are chosen on the 4 training folds by pooled F0.5 of the COMBINED system; 'recovery off' is an option
  (first, so ties keep it off).  PRE-SPECIFIED ACCEPTANCE RULE (written before the first run): keep the module only if (1) the paired-bootstrap 95% interval of the
  recall gain over BASELINE excludes 0, and (2) the F0.5 change is not clearly negative (its interval does not lie entirely below 0). Otherwise REMOVE it.
  Secondary control (not a third system): the same recovery WITHOUT the Isolation-Forest confirmation, to show whether the independent evidence matters."""
import sys, json, importlib.util; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, WINDOW
from src.adaptive_threshold import local_z, detect
spec = importlib.util.spec_from_file_location("e1", "scripts/14_exp1_adaptive_threshold.py"); e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
from src.evaluate import aggregate
from src.metrics import overlap
from src.nasa_eval import counts_nasa, prf_nasa
SEEDS, chans, test_ch, val_ch, GT, N, CACHE, V4 = e1.SEEDS, e1.chans, e1.test_ch, e1.val_ch, e1.GT, e1.N, e1.CACHE, e1.V4
K_LO, MARGIN = 2.0, 50
CFG_FULL = [None] + [(kt, ki) for kt in (4, 6, 8, 12) for ki in (2, 4, 6)]       # None = recovery off
CFG_TCNONLY = [None] + [(kt, None) for kt in (4, 6, 8, 12)]
_zc = {}


def zs(s, c):
    if (s, c) not in _zc:
        err = np.load(SCORES_DIR / f"tcn_seed{s}" / f"{c}.npz")["error"]; ifs = np.load(SCORES_DIR / f"iforest_seed{s}" / f"{c}.npz")["score"]
        z, es = local_z(err, 105, 3000, "global"); zi, _ = local_z(ifs, 105, 3000, "global"); _zc[(s, c)] = (z, es, zi)
    return _zc[(s, c)]


def recover(s, c, cfg):
    """the single best candidate for channel c, or []"""
    kt, ki = cfg; z, es, zi = zs(s, c)
    iv = detect(z, es, kt, K_LO)
    if not iv:
        return []
    best = max(iv, key=lambda p: z[p[0] - WINDOW:p[1] - WINDOW + 1].max()); a, b = best[0] - WINDOW, best[1] - WINDOW
    if ki is not None and zi[max(0, a - MARGIN):b + MARGIN + 1].max() < ki:
        return []
    return [best]


def run_family(cfgs, s, TM, fold):
    out, choice = {}, {}
    n = len(e1.GRID_THR)
    _, picks = e1.oof(TM, n, fold)
    for k in range(5):
        tr = [c for c in chans if fold[c] != k]; te = [c for c in chans if fold[c] == k]
        PI = {c: [tuple(x) for x in TM[str(picks[k])][c]] for c in chans}
        def combined(c, cfg):
            return PI[c] + (recover(s, c, cfg) if (cfg is not None and not PI[c]) else [])
        best, bf = None, -1
        for cfg in cfgs:
            f05 = prf_nasa([counts_nasa(GT[c], combined(c, cfg)) for c in tr])[2]
            if f05 > bf:
                best, bf = cfg, f05
        choice[k] = best
        for c in te:
            out[c] = combined(c, best)
    return out, choice


def main():
    fold = e1.folds(); R = {}; ch = {}
    for s in SEEDS:
        TM = json.load(open(CACHE / f"tm_seed{s}.json"))
        R[("baseline", s)], _ = e1.oof(TM, len(e1.GRID_THR), fold)
        R[("improved", s)], ch[("improved", s)] = run_family(CFG_FULL, s, TM, fold)
        R[("control_no_IF", s)], ch[("control_no_IF", s)] = run_family(CFG_TCNONLY, s, TM, fold)
        print("seed", s, "done; recovery settings chosen per fold (improved):", ch[("improved", s)], flush=True)
    parts = {k: {c: e1.channel_parts(v[c], GT[c], N[c]) for c in chans} for k, v in R.items()}
    names = {"baseline": "BASELINE  TCN -> NASA thresholding -> pruning", "improved": "IMPROVED  + gated recovery (TCN evidence + Isolation-Forest confirmation)", "control_no_IF": "control: gated recovery WITHOUT Isolation-Forest confirmation"}
    rows = []
    for nm, cs in (("all 81 channels", chans), ("61 test channels", test_ch), ("20 validation channels", val_ch)):
        for k in names:
            df = pd.DataFrame([aggregate([parts[(k, s)][c] for c in cs]) for s in SEEDS]); m, sd = df.mean(), df.std()
            rows.append({"channels": nm, "system": names[k], **{x: m[x] for x in ("precision", "recall", "F0.5", "mean_iou", "false_alarms", "events_found", "events_total")}, **{x + "_std": sd[x] for x in ("precision", "recall", "F0.5", "false_alarms")}})
    T = pd.DataFrame(rows); T.to_csv(V4 / "exp2_results.csv", index=False); pd.set_option("display.width", 250); print(T.drop(columns=[c for c in T.columns if c.endswith("_std")]).round(3).to_string(index=False))
    rng = np.random.RandomState(3); B = 1000; out = []
    for nm, cs in (("all 81 channels", chans), ("61 test channels", test_ch)):
        idx = [[cs[i] for i in rng.choice(len(cs), len(cs))] for _ in range(B)]
        boot = {k: pd.DataFrame([pd.DataFrame([aggregate([parts[(k, s)][c] for c in ii]) for s in SEEDS]).mean() for ii in idx]) for k in names}
        for k in ("improved", "control_no_IF"):
            for m in ("recall", "precision", "F0.5", "false_alarms"):
                d = (boot[k][m] - boot["baseline"][m]).values; lo, hi = np.percentile(d, [2.5, 97.5])
                out.append({"channels": nm, "system": k, "metric": m, "diff_vs_baseline": d.mean(), "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)})
    Bt = pd.DataFrame(out); Bt.to_csv(V4 / "exp2_bootstrap.csv", index=False); print("\nPaired bootstrap vs BASELINE:\n", Bt.round(3).to_string(index=False))
    # --- what the gate and the recovery actually did (per seed averages, all 81 channels) ---
    g = []
    for s in SEEDS:
        for k in ("improved", "control_no_IF"):
            gated = [c for c in chans if not R[("baseline", s)][c]]
            ev_in_gated = sum(len(GT[c]) for c in gated)
            added = {c: [p for p in R[(k, s)][c] if p not in R[("baseline", s)][c]] for c in gated}
            n_add = sum(len(v) for v in added.values()); tp_add = sum(1 for c in gated for p in added[c] if any(overlap(p, e) > 0 for e in GT[c]))
            g.append({"system": k, "seed": s, "gated_channels(no baseline detection)": len(gated), "true_events_in_gated_channels": ev_in_gated, "intervals_added": n_add, "of_which_hit_a_true_event": tp_add, "added_false_alarms": n_add - tp_add})
    G = pd.DataFrame(g); G.to_csv(V4 / "exp2_gate_activity.csv", index=False)
    print("\nGATE / RECOVERY ACTIVITY (all 81 channels, mean of 3 seeds):\n", G.groupby("system").mean(numeric_only=True).drop(columns="seed").round(1).to_string())
    # --- decision (pre-specified rule) ---
    b = Bt[(Bt.channels == "all 81 channels") & (Bt.system == "improved")].set_index("metric")
    rec_ok = b.loc["recall", "ci_low"] > 0; f_ok = not (b.loc["F0.5", "ci_high"] < 0)
    verdict = "KEEP" if (rec_ok and f_ok) else "REMOVE"
    print(f"\nPRE-SPECIFIED RULE: recall gain interval excludes 0: {rec_ok} | F0.5 not clearly worse: {f_ok}  =>  {verdict} the recovery module")
    json.dump({"verdict": verdict, "recall_gain_ci_excludes_zero": bool(rec_ok), "F0.5_not_clearly_worse": bool(f_ok),
               "choices": {f"{k[0]}_seed{k[1]}": {str(a): (list(b_) if b_ else "off") for a, b_ in v.items()} for k, v in ch.items()}}, open(V4 / "exp2_decision.json", "w"), indent=1)


main()
