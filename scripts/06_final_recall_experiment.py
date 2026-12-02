"""FINAL experiment (rules in results/final_experiment_protocol.md, fixed before running). One attempt, no further tuning.
Selects NASA-threshold settings on the 20 validation channels with a recall-oriented rule, re-tunes trimming on validation IoU,
saves results/final_experiment/seed{n}.json. Test channels are NOT used here."""
import sys, json; sys.path.insert(0, ".")
import numpy as np
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS
from src.data import load_labels, get_intervals, split_channels
from src.detection import make_score, rolling_stats, trim_intervals
from src.metrics import channel_counts
from src.nasa_eval import telemanom_intervals, counts_nasa, prf_nasa

WINDOW_MODEL = 50
GRID = [dict(p=p_, error_buffer=b_, smoothing_perc=s_) for p_ in (0.01, 0.03, 0.05, 0.08, 0.13, 0.25) for b_ in (20, 50, 100) for s_ in (0.02, 0.05, 0.1)]
TRIM_SV = [("ewm", 10), ("center", 21)]
TRIM_GRID = [dict(window=w, k_low=k) for w in (500, 2000) for k in (1.5, 2, 3, 4, 6)]

labels = load_labels(); val_ch, test_ch = split_channels(labels)
assert not set(val_ch) & set(test_ch)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
nasa = json.load(open(RESULTS_DIR / "nasa_original_intervals.json"))
floor = prf_nasa([counts_nasa(GT[c], [tuple(x) for x in nasa[c]]) for c in val_ch])[2]      # NASA's own F0.5 on the validation channels
print(f"floor (NASA original, validation F0.5) = {floor:.3f}", flush=True)
(RESULTS_DIR / "final_experiment").mkdir(exist_ok=True)

for seed in SEEDS:
    f = RESULTS_DIR / "final_experiment" / f"seed{seed}.json"
    if f.exists():
        continue
    raw = {c: np.load(SCORES_DIR / f"lstm_seed{seed}" / f"{c}.npz") for c in labels.chan_id}
    N = {c: len(raw[c]["error"]) for c in labels.chan_id}
    grid_rows = []
    for ov in GRID:
        iv = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW_MODEL, **ov) for c in val_ch}
        p, r, f05, tp, fp, fn = prf_nasa([counts_nasa(GT[c], iv[c]) for c in val_ch])
        grid_rows.append({**ov, "val_precision": p, "val_recall": r, "val_F0.5": f05, "val_FP": fp})
    ok = [g for g in grid_rows if g["val_F0.5"] >= floor]
    if ok:
        chosen = max(ok, key=lambda g: (g["val_recall"], g["val_F0.5"], -g["val_FP"])); rule = "recall-oriented (floor met)"
    else:
        chosen = max(grid_rows, key=lambda g: g["val_F0.5"]); rule = "FALLBACK: no setting reached the floor; highest val F0.5"
    ov = {k: chosen[k] for k in ("p", "error_buffer", "smoothing_perc")}
    detected = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW_MODEL, **ov) for c in labels.chan_id}

    best_r, best_iou, caches = None, -1, {}
    for sv in TRIM_SV:
        score = {c: make_score(raw[c]["error"], *sv) for c in labels.chan_id}
        stats = {c: {w: rolling_stats(score[c], w) for w in (500, 2000)} for c in labels.chan_id}
        caches[sv] = (score, stats)
        for g in TRIM_GRID:
            iv = {c: trim_intervals(detected[c], score[c], stats[c][g["window"]], g["k_low"]) for c in val_ch}
            miou = float(np.mean([x for c in val_ch for x in channel_counts(N[c], GT[c], iv[c])["ious"]]))
            if miou > best_iou:
                best_r, best_iou = {"sv": sv, **g}, miou
    score, stats = caches[tuple(best_r["sv"])]
    trimmed = {c: trim_intervals(detected[c], score[c], stats[c][best_r["window"]], best_r["k_low"]) for c in labels.chan_id}
    json.dump({"seed": seed, "floor": floor, "rule": rule, "chosen": chosen, "validation_grid": grid_rows, "trim_settings": best_r,
               "val_mean_iou": best_iou, "intervals": {"detected": detected, "trimmed": trimmed}}, open(f, "w"), default=int)
    print(f"seed {seed}: {rule}; chosen {ov}; val P {chosen['val_precision']:.3f} R {chosen['val_recall']:.3f} F0.5 {chosen['val_F0.5']:.3f}", flush=True)
print("DONE")
