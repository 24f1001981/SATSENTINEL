"""SATSENTINEL dashboard API: NASA Telemanom vs SATSENTINEL v1 (LSTM), v2 (GRU) and final v3 (TCN). Everything is read from the saved result files."""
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
V3 = RESULTS_DIR / "v3"
SEEDS = [0, 1, 2]
SHOWN_CHANNELS = ["A-5", "A-6", "B-1", "D-12", "D-13", "D-14", "E-10", "E-11", "E-2", "E-7", "E-8", "F-8", "G-3", "G-7", "M-7", "T-5", "D-11", "P-10", "S-2"]
J = lambda p: json.load(open(p))
tup = lambda d: {c: [tuple(x) for x in v] for c, v in d.items()}
labels = load_labels(); val_ch, test_ch = split_channels(labels)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
SPACECRAFT = dict(zip(labels.chan_id, labels.spacecraft))
# systems: key -> (display name, experiment id in results/v3/experiments.csv, model file)
SYSTEMS = {"nasa": ("NASA Telemanom", "E7", None), "v1": ("SATSENTINEL v1 (LSTM)", "E1", "lstm"), "v2": ("SATSENTINEL v2 (GRU)", "E2", "gru"), "v3": ("SATSENTINEL final · v3 (TCN)", "E3", "tcn")}
COLORS = {"nasa": "#2563eb", "v1": "#f59e0b", "v2": "#9333ea", "v3": "#dc2626"}
IV = {"nasa": {0: tup(J(RESULTS_DIR / "nasa_original_intervals.json"))}}
for k, (_, _, m) in SYSTEMS.items():
    if m:
        IV[k] = {s: tup(J(V3 / "predictors" / f"{m}_seed{s}.json")["intervals"]["trimmed"]) for s in SEEDS}
EXP = pd.read_csv(V3 / "experiments.csv").set_index("id")
CMP = pd.read_csv(V3 / "comparisons_bootstrap.csv")
PER_SEED = pd.read_csv(V3 / "predictor_comparison_per_seed.csv")
METRICS = [("precision", "Precision", True, "0-1"), ("recall", "Recall", True, "0-1"), ("F0.5", "F0.5 (primary)", True, "0-1"),
           ("strict_F0.5_iou0.5", "Strict F0.5 (IoU >= 0.5)", True, "0-1"), ("mean_iou", "Mean IoU", True, "0-1"),
           ("start_error", "Start error (samples)", False, "samples"), ("end_error", "End error (samples)", False, "samples"), ("false_alarms", "False alarms", False, "count")]


def get_iv(k, seed, c):
    return IV[k][0][c] if k == "nasa" else IV[k][seed][c]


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
    fa = sum(1 for p in pred if not any(overlap(p, g) > 0 for g in gt))
    return rows, {"found": n["tp"], "missed": n["fn"], "false_alarms": fa, "n_pred": len(pred)}


def demo_channel():
    best, bs = None, -1
    for c in [x for x in SHOWN_CHANNELS if x in test_ch]:
        r = {k: compare(GT[c], get_iv(k, 0, c)) for k in ("nasa", "v3")}
        if all(s["found"] == len(GT[c]) for _, s in r.values()):
            sc = sum(x["iou"] for k in r for x in r[k][0])
            if sc > bs:
                best, bs = c, sc
    return best or [x for x in SHOWN_CHANNELS if x in test_ch][0]


DEMO = demo_channel()


@app.get("/api/health")
def health():
    return {"status": "ok", "seeds": SEEDS, "demo_channel": DEMO, "systems": [{"key": k, "name": v[0], "color": COLORS[k]} for k, v in SYSTEMS.items()]}


@app.get("/api/summary")
def summary():
    out = []
    for key, label, hib, unit in METRICS:
        row = {"key": key, "label": label, "higher_is_better": hib, "unit": unit, "values": {}}
        for k, (_, eid, _) in SYSTEMS.items():
            row["values"][k] = {"mean": float(EXP.loc[eid, key]), "std": float(EXP.loc[eid, key + "_std"])}
        c = CMP[(CMP.A == "E3") & (CMP.B == "E7") & (CMP.metric == key)].iloc[0]
        kind = "better" if "better" in c.verdict_for_A else "worse" if "worse" in c.verdict_for_A else "none"
        row["v3_vs_nasa"] = {"delta": float(c.A_minus_B), "ci_low": float(c.ci_low), "ci_high": float(c.ci_high), "kind": kind,
                             "label": {"better": "Significantly better", "worse": "Significantly worse", "none": "No clear difference"}[kind]}
        out.append(row)
    return {"n_test_channels": len(test_ch), "n_test_events": int(EXP.loc["E7", "events_total"]), "n_seeds": 3, "metrics": out,
            "systems": [{"key": k, "name": v[0], "color": COLORS[k]} for k, v in SYSTEMS.items()]}


@app.get("/api/seeds")
def seeds():
    m = {"lstm": "v1", "gru": "v2", "tcn": "v3"}
    return [{"system": m[r.model], "seed": int(r.seed), "precision": float(r.trimmed_precision), "recall": float(r.trimmed_recall), "F0.5": float(r["trimmed_F0.5"])} for _, r in PER_SEED.iterrows()]


@app.get("/api/strengths")
def strengths():
    res = {"n_test_channels": len(test_ch), "systems": {}}
    for k in SYSTEMS:
        seeds_ = [0] if k == "nasa" else SEEDS
        ch = [sum(1 for c in test_ch if compare(GT[c], get_iv(k, s, c))[1]["false_alarms"] > 0) for s in seeds_]
        res["systems"][k] = {"false_alarms": float(EXP.loc[SYSTEMS[k][1], "false_alarms"]), "channels_with_false_alarm": float(np.mean(ch))}
    n = res["systems"]["nasa"]["false_alarms"]
    res["v3_false_alarm_reduction_pct"] = 100 * (1 - res["systems"]["v3"]["false_alarms"] / n)
    return res


@app.get("/api/channels")
def channels():
    return [{"chan_id": c, "spacecraft": SPACECRAFT[c], "set": "validation" if c in val_ch else "test", "n_true": len(GT[c])} for c in SHOWN_CHANNELS]


@app.get("/api/channel/{chan_id}")
def channel(chan_id: str, seed: int = 0, max_points: int = 1500):
    if chan_id not in GT:
        raise HTTPException(404, f"unknown channel {chan_id}")
    if seed not in SEEDS:
        raise HTTPException(404, f"unknown seed {seed}")
    series = np.load(DATA_DIR / "test" / f"{chan_id}.npy")[:, 0].astype(float)
    n = len(series); step = max(1, int(np.ceil(n / max_points))); cut = (n // step) * step
    ys = series[:cut].reshape(-1, step).mean(axis=1); xs = (np.arange(len(ys)) * step + step / 2).tolist()
    lanes, tables, sums = {"true": [list(map(int, p)) for p in GT[chan_id]]}, {}, {}
    for k in SYSTEMS:
        iv = get_iv(k, seed, chan_id); lanes[k] = [list(map(int, p)) for p in iv]
        tables[k], sums[k] = compare(GT[chan_id], iv)
    return {"chan_id": chan_id, "spacecraft": SPACECRAFT[chan_id], "set": "validation" if chan_id in val_ch else "test", "length": n, "seed": seed,
            "x": xs, "y": [round(v, 5) for v in ys.tolist()], "true": lanes["true"], "lanes": lanes, "summaries": sums,
            "table": [{"true_start": g[0], "true_end": g[1], **{k: tables[k][i] for k in SYSTEMS}} for i, g in enumerate(GT[chan_id])]}




@app.middleware("http")
async def no_cache(request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
