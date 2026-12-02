"""Tune SATSENTINEL on the 20 VALIDATION channels, then measure on the 61 TEST channels (once per seed).
Fixed in advance (not chosen from test numbers):
  SATSENTINEL = small LSTM predictor + NASA thresholding with settings (p, error_buffer, smoothing_perc) tuned on
                validation F0.5  +  boundary trimming (k_low, window) tuned on validation mean IoU.
Variants saved per seed: default (NASA settings, reference only) | tuned | trimmed (= SATSENTINEL).
Resumable; every seed's results are kept (also unsuccessful ones). Usage: python scripts/03_tune_and_test.py [seeds...]"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from src.config import SCORES_DIR, RESULTS_DIR, SEEDS
from src.data import load_labels, get_intervals, split_channels
from src.detection import make_score, rolling_stats, trim_intervals
from src.metrics import channel_counts
from src.nasa_eval import telemanom_intervals, counts_nasa, prf_nasa
from src.evaluate import evaluate_predictions

WINDOW_MODEL = 50
TELE_GRID = [dict(p=p_, error_buffer=b_, smoothing_perc=s_) for p_ in (0.05, 0.13, 0.25) for b_ in (20, 50, 100) for s_ in (0.02, 0.05, 0.1)]
TRIM_SV = [("ewm", 10), ("center", 21)]
TRIM_GRID = [dict(window=w, k_low=k) for w in (500, 2000) for k in (1.5, 2, 3, 4, 6)]

labels = load_labels(); val_ch, test_ch = split_channels(labels)
assert not set(val_ch) & set(test_ch)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
(RESULTS_DIR / "satsentinel").mkdir(exist_ok=True)

for seed in ([int(a) for a in sys.argv[1:]] or SEEDS):
    f = RESULTS_DIR / "satsentinel" / f"seed{seed}.json"
    if f.exists():
        continue
    raw = {c: np.load(SCORES_DIR / f"lstm_seed{seed}" / f"{c}.npz") for c in labels.chan_id}
    N = {c: len(raw[c]["error"]) for c in labels.chan_id}
    default = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW_MODEL) for c in labels.chan_id}

    best_t, best_f = None, -1                                   # 1) NASA thresholding settings, tuned on validation F0.5
    for ov in TELE_GRID:
        iv = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW_MODEL, **ov) for c in val_ch}
        f05 = prf_nasa([counts_nasa(GT[c], iv[c]) for c in val_ch])[2]
        if f05 > best_f:
            best_t, best_f = ov, f05
    tuned = {c: telemanom_intervals(c, raw[c]["pred"], WINDOW_MODEL, **best_t) for c in labels.chan_id}

    best_r, best_iou, caches = None, -1, {}                     # 2) boundary trimming, tuned on validation mean IoU
    for sv in TRIM_SV:
        score = {c: make_score(raw[c]["error"], *sv) for c in labels.chan_id}
        stats = {c: {w: rolling_stats(score[c], w) for w in (500, 2000)} for c in labels.chan_id}
        caches[sv] = (score, stats)
        for g in TRIM_GRID:
            iv = {c: trim_intervals(tuned[c], score[c], stats[c][g["window"]], g["k_low"]) for c in val_ch}
            miou = float(np.mean([x for c in val_ch for x in channel_counts(N[c], GT[c], iv[c])["ious"]]))
            if miou > best_iou:
                best_r, best_iou = {"sv": sv, **g}, miou
    score, stats = caches[tuple(best_r["sv"])]
    trimmed = {c: trim_intervals(tuned[c], score[c], stats[c][best_r["window"]], best_r["k_low"]) for c in labels.chan_id}

    json.dump({"seed": seed, "tuned_threshold_settings": best_t, "val_F0.5": best_f, "trim_settings": best_r, "val_mean_iou": best_iou,
               "intervals": {"default": default, "tuned": tuned, "trimmed": trimmed}}, open(f, "w"), default=int)
    print(f"seed {seed}: tuned {best_t} (val F0.5 {best_f:.3f}); trim {best_r} (val IoU {best_iou:.3f})", flush=True)

# ---- measure on the 61 test channels (identical evaluation function for every variant) ----
rows = []
for seed in ([int(a) for a in sys.argv[1:]] or SEEDS):
    d = json.load(open(RESULTS_DIR / "satsentinel" / f"seed{seed}.json"))
    N = {c: len(np.load(SCORES_DIR / f"lstm_seed{seed}" / f"{c}.npz")["error"]) for c in labels.chan_id}
    for variant, iv in d["intervals"].items():
        rows.append({"seed": seed, "variant": variant, **evaluate_predictions({c: [tuple(x) for x in v] for c, v in iv.items()}, test_ch, GT, N)})
df = pd.DataFrame(rows); df.to_csv(RESULTS_DIR / "satsentinel_per_seed.csv", index=False)
num = df.drop(columns="seed").groupby("variant").agg(["mean", "std"])
num.columns = [f"{a}_{b}" for a, b in num.columns]; num.to_csv(RESULTS_DIR / "satsentinel_summary.csv")
pd.set_option("display.width", 220)
print(df.round(3).to_string(index=False))
