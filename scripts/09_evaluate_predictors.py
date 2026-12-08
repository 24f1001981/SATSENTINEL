"""SATSENTINEL 3.0 / Phase 2 + experiments E1-E3: the same protocol (scripts/03) for every predictor.
  python scripts/09_evaluate_predictors.py run lstm 0      one (model, seed) job: tune thresholding + trimming on the 20 validation channels
  python scripts/09_evaluate_predictors.py verify          re-run the ORIGINAL LSTM (seed 0) through this code, compare to the saved results
  python scripts/09_evaluate_predictors.py select          choose the best predictor from VALIDATION numbers only; write the comparison table
Selection rule (fixed before looking at any test number): highest mean-over-seeds validation F0.5 of the tuned thresholding step;
ties -> lower validation false alarms. LSTM is a candidate too, so 'no change' is a possible outcome."""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS, WINDOW
from src.data import load_labels, get_intervals, split_channels
from src.nasa_eval import telemanom_intervals
from src.pipeline import threshold_grid_on_val, best_by_f05, thr_keys, tune_refinement
from src.detection import make_score
from src.metrics import mean_pr_auc
from src.evaluate import evaluate_predictions
from src.models import build_predictor, n_params

OUT = RESULTS_DIR / "v3" / "predictors"; OUT.mkdir(parents=True, exist_ok=True)
labels = load_labels(); val_ch, test_ch = split_channels(labels); chans = labels.chan_id.tolist()
GT = {c: get_intervals(labels, c) for c in chans}


def load(model, seed):
    return {c: np.load(SCORES_DIR / f"{model}_seed{seed}" / f"{c}.npz") for c in chans}


def cached_grid(path, fn, budget=240):
    """threshold grid on validation, checkpointed after every grid point; stops cleanly when the time budget is used up."""
    from src.pipeline import GRID_THR
    rows = json.load(open(path)) if path.exists() else []
    t0 = time.time()
    for ov in GRID_THR[len(rows):]:
        if time.time() - t0 > budget:
            print(f"checkpoint {len(rows)}/{len(GRID_THR)} - run again", flush=True); sys.exit(0)
        rows += threshold_grid_on_val(fn, val_ch, GT, [ov])
        json.dump(rows, open(path, "w"))
    return rows


def run(model, seed):
    f = OUT / f"{model}_seed{seed}.json"
    if f.exists():
        return json.load(open(f))
    t0 = time.time(); raw = load(model, seed); N = {c: len(raw[c]["error"]) for c in chans}
    rows = cached_grid(OUT / f"{model}_seed{seed}.grid.json", lambda c, **ov: telemanom_intervals(c, raw[c]["pred"], WINDOW, **ov))
    best = best_by_f05(rows); ov = thr_keys(best)
    tuned = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW, **ov) for c in chans}
    err = {c: raw[c]["error"] for c in chans}
    trim, val_iou, val_iou_off, trimmed = tune_refinement(tuned, err, chans, val_ch, GT, N, allow_off=False)   # original system: trimming always on
    d = {"model": model, "seed": seed, "threshold_settings": ov, "val_F0.5": best["val_F0.5"], "val_precision": best["val_precision"],
         "val_recall": best["val_recall"], "val_FP": best["val_FP"], "trim_settings": trim, "val_mean_iou": val_iou, "val_mean_iou_untrimmed": val_iou_off,
         "validation_grid": rows, "intervals": {"detected": tuned, "trimmed": trimmed}}
    json.dump(d, open(f, "w"), default=int)
    print(f"{model} seed {seed}: {ov} val F0.5 {best['val_F0.5']:.3f} (P {best['val_precision']:.3f} R {best['val_recall']:.3f}); trim {trim} val IoU {val_iou:.3f} [{time.time()-t0:.0f}s]", flush=True)
    return d


def verify():
    d = run("lstm", 0); old = json.load(open(RESULTS_DIR / "satsentinel" / "seed0.json"))
    same_t = all([tuple(x) for x in d["intervals"]["detected"][c]] == [tuple(x) for x in old["intervals"]["tuned"][c]] for c in chans)
    same_r = all([tuple(x) for x in d["intervals"]["trimmed"][c]] == [tuple(x) for x in old["intervals"]["trimmed"][c]] for c in chans)
    same_s = d["threshold_settings"] == old["tuned_threshold_settings"] and abs(d["val_F0.5"] - old["val_F0.5"]) < 1e-12
    res = {"identical_thresholding_intervals_all_81_channels": same_t, "identical_trimmed_intervals_all_81_channels": same_r, "identical_selected_settings": same_s}
    json.dump(res, open(RESULTS_DIR / "v3" / "regression_check.json", "w"), indent=1); print(res)


def import_lstm(seed):
    """E1 is 'already available': take the saved original run (no recomputation) in the same file format."""
    f = OUT / f"lstm_seed{seed}.json"
    if f.exists():
        return
    old = json.load(open(RESULTS_DIR / "satsentinel" / f"seed{seed}.json"))
    json.dump({"model": "lstm", "seed": seed, "threshold_settings": old["tuned_threshold_settings"], "val_F0.5": old["val_F0.5"], "trim_settings": old["trim_settings"],
               "val_mean_iou": old["val_mean_iou"], "imported_from": f"results/satsentinel/seed{seed}.json",
               "intervals": {"detected": old["intervals"]["tuned"], "trimmed": old["intervals"]["trimmed"]}}, open(f, "w"), default=int)


def select():
    for s in SEEDS:
        import_lstm(s)
    models = ["lstm", "gru", "tcn"]
    jobs = {m: [json.load(open(OUT / f"{m}_seed{s}.json")) for s in SEEDS] for m in models}
    val = {m: float(np.mean([j["val_F0.5"] for j in js])) for m, js in jobs.items()}
    # validation FP of the chosen settings (lstm imported files have no grid -> recompute from intervals)
    def val_fp(js):
        from src.nasa_eval import counts_nasa
        return float(np.mean([sum(counts_nasa(GT[c], [tuple(x) for x in j["intervals"]["detected"][c]])["fp"] for c in val_ch) for j in js]))
    fps = {m: val_fp(js) for m, js in jobs.items()}
    best = sorted(models, key=lambda m: (-round(val[m], 6), fps[m]))[0]
    sel = {"rule": "highest mean validation F0.5 over 3 seeds; ties -> fewer validation false alarms", "validation_F0.5": val, "validation_false_alarms": fps, "selected": best}
    json.dump(sel, open(RESULTS_DIR / "v3" / "predictor_selection.json", "w"), indent=1)
    print("SELECTION (validation only):", json.dumps(sel, indent=1), flush=True)

    # ---- comparison table (test numbers are reported, never used for the selection above) ----
    N = {c: len(np.load(SCORES_DIR / "lstm_seed0" / f"{c}.npz")["error"]) for c in chans}
    rows = []
    for m in models:
        net = build_predictor(m, 25, 32)
        for s, j in zip(SEEDS, jobs[m]):
            raw = load(m, s)
            ev = {k: [tuple(x) for x in v] for k, v in j["intervals"]["trimmed"].items()}
            ev_det = {k: [tuple(x) for x in v] for k, v in j["intervals"]["detected"].items()}
            ytrue = {c: np.load(RESULTS_DIR.parent / "data" / "nasa" / "test" / f"{c}.npy")[:, 0] for c in test_ch}
            normal_mae, ratio = [], []
            for c in test_ch:
                e = raw[c]["error"][WINDOW:]; mask = np.zeros(len(raw[c]["error"]), bool)
                for a, b in GT[c]:
                    mask[a:b + 1] = True
                mask = mask[WINDOW:]
                rng = np.ptp(ytrue[c]) or 1.0
                normal_mae.append(e[~mask].mean() / rng)
                if mask.any() and (~mask).any():
                    ratio.append(e[mask].mean() / max(e[~mask].mean(), 1e-9))
            sc = lambda ch: [make_score(raw[c]["error"], "center", 21) for c in ch]
            row = {"model": m, "seed": s, "parameters": n_params(net), "val_F0.5_after_tuning": j["val_F0.5"],
                   "val_PR_AUC_of_error_score": mean_pr_auc(sc(val_ch), [GT[c] for c in val_ch], [N[c] for c in val_ch]),
                   "test_PR_AUC_of_error_score": mean_pr_auc(sc(test_ch), [GT[c] for c in test_ch], [N[c] for c in test_ch]),
                   "test_normal_MAE_over_range": float(np.mean(normal_mae)), "test_anomaly_to_normal_error_ratio_median": float(np.median(ratio))}
            for tag, iv in (("detected", ev_det), ("trimmed", ev)):
                r = evaluate_predictions(iv, test_ch, GT, N)
                row.update({f"{tag}_{k}": r[k] for k in ("precision", "recall", "F0.5", "strict_F0.5_iou0.5", "mean_iou", "start_error", "end_error", "false_alarms")})
            rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(RESULTS_DIR / "v3" / "predictor_comparison_per_seed.csv", index=False)
    num = df.drop(columns="seed").groupby("model").agg(["mean", "std"]); num.columns = [f"{a}_{b}" for a, b in num.columns]
    num.to_csv(RESULTS_DIR / "v3" / "predictor_comparison.csv"); pd.set_option("display.width", 250)
    print(num[[c for c in num.columns if c.endswith("_mean")]].round(3).T.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif cmd == "verify":
        verify()
    elif cmd == "select":
        select()
