"""SATSENTINEL dashboard backend (FastAPI). Serves the saved results and per-channel predictions; the frontend is served from /.
Run:  uvicorn backend.main:app --port 8000      then open http://127.0.0.1:8000"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from src.config import RESULTS_DIR, DATA_DIR
from src.data import load_labels, get_intervals, split_channels
from src.metrics import overlap, iou
from src.nasa_eval import counts_nasa

app = FastAPI(title="SATSENTINEL dashboard API")

# channels offered in the dashboard dropdown (hand-picked for the demo; summary numbers use all 61 test channels)
SHOWN_CHANNELS = ["A-5", "A-6", "B-1", "D-12", "D-13", "D-14", "E-10", "E-11", "E-2", "E-7", "E-8", "F-8", "G-3", "G-7", "M-7", "T-5",
                  "D-11", "P-10", "S-2"]

METRICS = [  # key, label, higher_is_better, unit
    ("precision", "Precision", True, "0-1"), ("recall", "Recall", True, "0-1"), ("F0.5", "F0.5 (primary)", True, "0-1"),
    ("strict_F0.5_iou0.5", "Strict F0.5 (IoU >= 0.5)", True, "0-1"), ("mean_iou", "Mean IoU", True, "0-1"),
    ("start_error", "Start error (samples)", False, "samples"), ("end_error", "End error (samples)", False, "samples"),
    ("false_alarms", "False alarms", False, "count")]

labels = load_labels()
val_ch, test_ch = split_channels(labels)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
SPACECRAFT = dict(zip(labels.chan_id, labels.spacecraft))
NASA = {c: [tuple(x) for x in v] for c, v in json.load(open(RESULTS_DIR / "nasa_original_intervals.json")).items()}
SEEDS = {}
for f in sorted((RESULTS_DIR / "satsentinel").glob("seed*.json")):
    d = json.load(open(f)); SEEDS[d["seed"]] = {c: [tuple(x) for x in v] for c, v in d["intervals"]["trimmed"].items()}


def verdict(delta, lo, hi, higher_better):
    if lo > 0 or hi < 0:
        better = (lo > 0) == higher_better
        return {"label": "SATSENTINEL significantly " + ("better" if better else "worse"), "kind": "better" if better else "worse"}
    ahead = (delta > 0) == higher_better
    return {"label": "No clear difference (" + ("SATSENTINEL" if ahead else "NASA") + " ahead on average)", "kind": "none"}


def pick_demo_channel():
    """A shown test channel where BOTH systems found every true anomaly (best summed IoU) - a good first view."""
    best, best_score = SHOWN_CHANNELS[0], -1
    for c in [x for x in SHOWN_CHANNELS if x in test_ch]:
        rn, sn = compare(GT[c], NASA[c]); rs, ss = compare(GT[c], SEEDS[min(SEEDS)][c])
        if sn["found"] == len(GT[c]) and ss["found"] == len(GT[c]):
            score = sum(r["iou"] for r in rn) + sum(r["iou"] for r in rs)
            if score > best_score:
                best, best_score = c, score
    return best


@app.get("/api/health")
def health():
    return {"status": "ok", "seeds": sorted(SEEDS), "test_channels": len(test_ch), "demo_channel": DEMO_CHANNEL}


@app.get("/api/summary")
def summary():
    h2h = pd.read_csv(RESULTS_DIR / "head_to_head.csv")
    nasa_row = h2h.iloc[0]
    per_seed = pd.read_csv(RESULTS_DIR / "satsentinel_per_seed.csv")
    per_seed = per_seed[per_seed.variant == "trimmed"]
    boot = pd.read_csv(RESULTS_DIR / "head_to_head_bootstrap.csv").set_index("metric")
    rows = []
    for key, label, hb, unit in METRICS:
        b = boot.loc[key]
        rows.append({"key": key, "label": label, "unit": unit, "higher_is_better": hb, "nasa": float(nasa_row[key]),
                     "sat_mean": float(per_seed[key].mean()), "sat_std": float(per_seed[key].std()),
                     "delta": float(b["delta_SATSENTINEL_minus_NASA"]), "ci_low": float(b["ci95_low"]), "ci_high": float(b["ci95_high"]),
                     "verdict": verdict(float(b["delta_SATSENTINEL_minus_NASA"]), float(b["ci95_low"]), float(b["ci95_high"]), hb)})
    events = int(per_seed["events_total"].iloc[0])
    return {"n_test_channels": len(test_ch), "n_validation_channels": len(val_ch), "n_test_events": events, "n_seeds": len(per_seed), "metrics": rows}


@app.get("/api/seeds")
def seeds():
    df = pd.read_csv(RESULTS_DIR / "satsentinel_per_seed.csv")
    df = df[df.variant == "trimmed"]
    return [{"seed": int(r["seed"]), **{k: float(r[k]) for k, *_ in METRICS}} for _, r in df.iterrows()]


@app.get("/api/overview")
def overview():
    audit = pd.read_csv(RESULTS_DIR / "dataset_audit.csv")
    by = audit.groupby("spacecraft").agg(channels=("chan_id", "count"), anomalies=("n_anomalies", "sum")).reset_index()
    nasa_all = pd.read_csv(RESULTS_DIR / "nasa_original_protocol.csv")
    return {"spacecraft": by.to_dict("records"), "channels_total": int(len(audit)), "anomalies_total": int(audit.n_anomalies.sum()),
            "validation_channels": len(val_ch), "test_channels": len(test_ch),
            "nasa_all_rows": nasa_all[nasa_all.subset == "ALL"].round(3).to_dict("records")[0]}


@app.get("/api/strengths")
def strengths():
    """Numbers that show where SATSENTINEL is stronger (all computed from the saved predictions, all 61 test channels)."""
    def stats(pred):
        fa = [compare(GT[c], pred[c])[1]["false_alarms"] for c in test_ch]
        return {"false_alarms": int(sum(fa)), "channels_with_false_alarm": int(sum(1 for x in fa if x > 0))}
    n = stats(NASA); per_seed = {k: stats(SEEDS[k]) for k in sorted(SEEDS)}
    fa_mean = float(np.mean([v["false_alarms"] for v in per_seed.values()]))
    ch_mean = float(np.mean([v["channels_with_false_alarm"] for v in per_seed.values()]))
    return {"n_test_channels": len(test_ch), "nasa": n, "satsentinel_per_seed": per_seed,
            "satsentinel_false_alarms_mean": fa_mean, "satsentinel_channels_with_false_alarm_mean": ch_mean,
            "false_alarm_reduction_pct": 100.0 * (n["false_alarms"] - fa_mean) / n["false_alarms"] if n["false_alarms"] else 0.0}


@app.get("/api/channels")
def channels():
    return [{"chan_id": c, "spacecraft": SPACECRAFT[c], "set": "validation" if c in val_ch else "test", "n_true": len(GT[c])}
            for c in SHOWN_CHANNELS]


def compare(gt, pred):
    rows = []
    for g in gt:
        cands = [p for p in pred if overlap(g, p) > 0]
        if cands:
            b = max(cands, key=lambda p: iou(g, p))
            rows.append({"found": True, "start": b[0], "end": b[1], "iou": round(iou(g, b), 3), "start_err": abs(b[0] - g[0]), "end_err": abs(b[1] - g[1])})
        else:
            rows.append({"found": False, "start": None, "end": None, "iou": 0.0, "start_err": None, "end_err": None})
    n = counts_nasa(gt, pred)
    false_alarms = sum(1 for p in pred if not any(overlap(p, g) > 0 for g in gt))
    return rows, {"found": n["tp"], "missed": n["fn"], "false_alarms": false_alarms, "n_pred": len(pred)}


@app.get("/api/channel/{chan_id}")
def channel(chan_id: str, seed: int = 0, max_points: int = 1500):
    if chan_id not in GT:
        raise HTTPException(404, f"unknown channel {chan_id}")
    if seed not in SEEDS:
        raise HTTPException(404, f"unknown seed {seed}; available {sorted(SEEDS)}")
    series = np.load(DATA_DIR / "test" / f"{chan_id}.npy")[:, 0].astype(float)
    n = len(series); step = max(1, int(np.ceil(n / max_points)))
    cut = (n // step) * step
    ys = series[:cut].reshape(-1, step).mean(axis=1)
    xs = (np.arange(len(ys)) * step + step / 2).tolist()
    gt, nasa, sat = GT[chan_id], NASA[chan_id], SEEDS[seed][chan_id]
    n_rows, n_sum = compare(gt, nasa); s_rows, s_sum = compare(gt, sat)
    return {"chan_id": chan_id, "spacecraft": SPACECRAFT[chan_id], "set": "validation" if chan_id in val_ch else "test", "length": n, "seed": seed,
            "x": xs, "y": [round(v, 5) for v in ys.tolist()], "true": [list(map(int, g)) for g in gt], "nasa": [list(map(int, p)) for p in nasa],
            "satsentinel": [list(map(int, p)) for p in sat],
            "table": [{"true_start": g[0], "true_end": g[1], "nasa": a, "satsentinel": b} for g, a, b in zip(gt, n_rows, s_rows)],
            "nasa_summary": n_sum, "satsentinel_summary": s_sum}


DEMO_CHANNEL = pick_demo_channel()
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
