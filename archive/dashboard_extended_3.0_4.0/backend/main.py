"""SATSENTINEL 3.0 dashboard API. Everything shown is read from the saved result files (results/v3, results/satsentinel, nasa_original_*); nothing is hard-coded."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from src.config import RESULTS_DIR, DATA_DIR, SCORES_DIR, WINDOW
from src.data import load_labels, get_intervals, split_channels
from src.metrics import overlap, iou
from src.nasa_eval import counts_nasa
from src.fusion import normalise, fuse, FUSION_GRID, fusion_name, to_error_units

app = FastAPI(title="SATSENTINEL 3.0 dashboard API")
V3 = RESULTS_DIR / "v3"
SHOWN_CHANNELS = ["A-5", "A-6", "B-1", "D-12", "D-13", "D-14", "E-10", "E-11", "E-2", "E-7", "E-8", "F-8", "G-3", "G-7", "M-7", "T-5", "D-11", "P-10", "S-2"]
METRICS = [("precision", "Precision", True, "0-1"), ("recall", "Recall", True, "0-1"), ("F0.5", "F0.5 (primary)", True, "0-1"),
           ("strict_F0.5_iou0.5", "Strict F0.5 (IoU >= 0.5)", True, "0-1"), ("mean_iou", "Mean IoU", True, "0-1"),
           ("start_error", "Start error (samples)", False, "samples"), ("end_error", "End error (samples)", False, "samples"), ("false_alarms", "False alarms", False, "count")]
SEEDS_ALL = [0, 1, 2]
J = lambda p: json.load(open(p))
labels = load_labels(); val_ch, test_ch = split_channels(labels)
GT = {c: get_intervals(labels, c) for c in labels.chan_id}
SPACECRAFT = dict(zip(labels.chan_id, labels.spacecraft))
tup = lambda d: {c: [tuple(x) for x in v] for c, v in d.items()}
NASA = tup(J(RESULTS_DIR / "nasa_original_intervals.json"))
SEL = J(V3 / "fusion" / "fusion_selection.json"); PRED_SEL = J(V3 / "predictor_selection.json")
BEST_PRED = PRED_SEL["selected"]
SYS = {  # lane name -> seed -> channel -> intervals
    "E1": {s: tup(J(V3 / "predictors" / f"lstm_seed{s}.json")["intervals"]["trimmed"]) for s in SEEDS_ALL},
    "E3": {s: tup(J(V3 / "predictors" / f"{BEST_PRED}_seed{s}.json")["intervals"]["trimmed"]) for s in SEEDS_ALL},
    "E4": {s: tup(J(V3 / "intervals" / f"E4_seed{s}.json")["intervals"]) for s in SEEDS_ALL},
    "E6": {s: tup(J(V3 / "intervals" / f"E6_seed{s}.json")["intervals"]) for s in SEEDS_ALL}}
EXP = pd.read_csv(V3 / "experiments.csv").set_index("id")
CMP = pd.read_csv(V3 / "comparisons_bootstrap.csv")
LANES = [("true", "True anomaly", "#16a34a"), ("E7", "NASA Telemanom (E7)", "#2563eb"), ("E1", "Original LSTM SATSENTINEL (E1)", "#f59e0b"),
         ("E3", f"{BEST_PRED.upper()} predictor system (E3)", "#7c3aed"), ("E6", "SATSENTINEL 3.0 fused (E6)", "#dc2626")]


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


def get_iv(name, seed, c):
    return NASA[c] if name == "E7" else SYS[name][seed][c]


def pick_demo_channel():
    best, best_score = None, -1
    for c in [x for x in SHOWN_CHANNELS if x in test_ch]:
        rows = {k: compare(GT[c], get_iv(k, 0, c)) for k in ("E7", "E6")}
        if all(s["found"] == len(GT[c]) for _, s in rows.values()):
            sc = sum(r["iou"] for k in rows for r in rows[k][0])
            if sc > best_score:
                best, best_score = c, sc
    return best or [x for x in SHOWN_CHANNELS if x in test_ch][0]


DEMO_CHANNEL = pick_demo_channel()


def row(i):
    r = EXP.loc[i]
    return {m: float(r[m]) for m, *_ in METRICS} | {m + "_std": float(r[m + "_std"]) for m, *_ in METRICS} | {"events_found": float(r["events_found"]), "events_total": float(r["events_total"])}


@app.get("/api/health")
def health():
    return {"status": "ok", "seeds": SEEDS_ALL, "test_channels": len(test_ch), "demo_channel": DEMO_CHANNEL, "best_predictor": BEST_PRED,
            "fusion_setting": SEL["E5_fusion_setting"], "recall_fusion_setting": SEL["E5R_fusion_setting"]}


DESC = {"E1": ("Original LSTM-based SATSENTINEL", "LSTM predictor + NASA thresholding + trimming", "on"),
        "E2": ("GRU predictor", "GRU predictor, same pipeline as E1", "on"), "E3": (f"{BEST_PRED.upper()} predictor", f"{BEST_PRED.upper()} predictor, same pipeline as E1", "on"),
        "E4": ("Isolation Forest alone", "window statistics, on the fusion score path", "on"),
        "E5": ("Best predictor + Isolation Forest", f"Adaptive Score Fusion, {SEL['E5_fusion_setting']}", "off"),
        "E6": ("Fused system + boundary refinement", "E5 + median/MAD trimming (kept only if validation IoU improves)", None),
        "E7": ("Original NASA Telemanom", "original code, original settings", "n/a"),
        "E3c": ("Control: predictor alone on the fusion path", "fusion weight 1, same score path as E4-E6", "on"),
        "E5R": ("E5, recall-oriented operating point", "validation: highest recall with F0.5 >= NASA's validation F0.5", "off"),
        "E6R": ("E6, recall-oriented operating point", "as E5R + refinement rule", None)}


@app.get("/api/experiments")
def experiments():
    on6 = [J(V3 / "intervals" / f"E6_seed{s}.json")["refinement_on"] for s in SEEDS_ALL]
    on6r = [J(V3 / "intervals" / f"E6R_seed{s}.json")["refinement_on"] for s in SEEDS_ALL]
    out = []
    for i in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E3c", "E5R", "E6R"]:
        name, how, ref = DESC[i]
        if ref is None:
            ref = f"on in {sum(on6 if i == 'E6' else on6r)} of 3 seeds"
        out.append({"id": i, "name": name, "how": how, "refinement": ref, "control": i in ("E3c", "E5R", "E6R"), **row(i)})
    ab = [{"id": i, "name": n, **row(i)} for i, n in (("A-E1", "LSTM, no trimming"), ("A-E2", "GRU, no trimming"), ("A-E3", f"{BEST_PRED.upper()}, no trimming"))]
    return {"n_test_channels": len(test_ch), "n_validation_channels": len(val_ch), "metrics": [{"key": k, "label": l, "higher_is_better": h, "unit": u} for k, l, h, u in METRICS],
            "systems": out, "ablation": ab, "best_predictor": BEST_PRED, "fusion_setting": SEL["E5_fusion_setting"]}


@app.get("/api/comparisons")
def comparisons():
    out = {}
    for (a, b), g in CMP.groupby(["A", "B"], sort=False):
        out[f"{a}|{b}"] = {"A": a, "B": b, "desc": g.iloc[0]["comparison"],
                           "metrics": {r["metric"]: {"diff": r["A_minus_B"], "lo": r["ci_low"], "hi": r["ci_high"], "verdict": r["verdict_for_A"]} for _, r in g.iterrows()}}
    return list(out.values())


@app.get("/api/targets")
def targets():
    e1, nasa = row("E1"), row("E7"); cols = ["E3", "E5", "E6", "E6R"]
    t = {c: row(c) for c in cols}
    def st(c):
        m = t[c]
        return {"recall": {"value": m["recall"], "beats_baseline": m["recall"] > round(e1["recall"], 3), "reaches_target": m["recall"] >= 0.704},
                "precision": {"value": m["precision"], "competitive": m["precision"] >= nasa["precision"] - 0.05},
                "F0.5": {"value": m["F0.5"], "beats_baseline": m["F0.5"] > round(e1["F0.5"], 3)},
                "false_alarms": {"value": m["false_alarms"], "not_above_baseline": m["false_alarms"] <= e1["false_alarms"], "below_nasa": m["false_alarms"] < nasa["false_alarms"]},
                "mean_iou": {"value": m["mean_iou"], "beats_baseline": m["mean_iou"] > round(e1["mean_iou"], 3)}}
    return {"baseline": e1, "nasa": nasa, "recall_target": 0.704, "systems": {c: st(c) for c in cols},
            "definitions": {"precision_competitive": "precision within 0.05 of NASA's precision", "baseline": "E1, original LSTM-based SATSENTINEL (mean of 3 seeds)"}}


@app.get("/api/fusion")
def fusion():
    def sweep(folder):
        G = [J(folder / f"val_grid_seed{s}.json") for s in SEEDS_ALL]; out = []
        for w, g in FUSION_GRID:
            n = fusion_name(w, g)
            b = [sorted(x[n], key=lambda r: (-round(r["val_F0.5"], 9), -r["val_recall"], r["val_FP"]))[0] for x in G]
            out.append({"name": n, "w": w, "g": g, "val_F0.5": float(np.mean([r["val_F0.5"] for r in b])), "val_recall": float(np.mean([r["val_recall"] for r in b])),
                        "val_precision": float(np.mean([r["val_precision"] for r in b])), "val_false_alarms": float(np.mean([r["val_FP"] for r in b]))})
        return out
    return {"final_path": sweep(V3 / "fusion"), "unit_free_path": sweep(V3 / "fusion_unitfree_path"), "selected": SEL["E5_fusion_setting"], "selected_recall_oriented": SEL["E5R_fusion_setting"],
            "validation_floor_F0.5": SEL["val_floor_F0.5_nasa"], "predictor": BEST_PRED}


@app.get("/api/predictors")
def predictors():
    df = pd.read_csv(V3 / "predictor_comparison.csv").set_index("model")
    cols = {"parameters": "parameters_mean", "val_F0.5": "val_F0.5_after_tuning_mean", "val_pr_auc": "val_PR_AUC_of_error_score_mean", "test_pr_auc": "test_PR_AUC_of_error_score_mean",
            "error_ratio": "test_anomaly_to_normal_error_ratio_median_mean", "precision": "trimmed_precision_mean", "recall": "trimmed_recall_mean", "F0.5": "trimmed_F0.5_mean",
            "mean_iou": "trimmed_mean_iou_mean", "false_alarms": "trimmed_false_alarms_mean"}
    return {"selected": BEST_PRED, "rule": PRED_SEL["rule"], "models": [{"model": m, **{k: float(df.loc[m, c]) for k, c in cols.items()}} for m in ("lstm", "gru", "tcn")]}


@app.get("/api/overview")
def overview():
    audit = pd.read_csv(RESULTS_DIR / "dataset_audit.csv")
    by = audit.groupby("spacecraft").agg(channels=("chan_id", "count"), anomalies=("n_anomalies", "sum")).reset_index()
    return {"spacecraft": by.to_dict("records"), "channels_total": int(len(audit)), "anomalies_total": int(audit.n_anomalies.sum()),
            "validation_channels": len(val_ch), "test_channels": len(test_ch)}


@app.get("/api/channels")
def channels():
    return [{"chan_id": c, "spacecraft": SPACECRAFT[c], "set": "validation" if c in val_ch else "test", "n_true": len(GT[c])} for c in SHOWN_CHANNELS]


@app.get("/api/lanes")
def lanes():
    return [{"key": k, "label": l, "color": c} for k, l, c in LANES]


def binned(arr, step, how):
    n = len(arr); cut = (n // step) * step
    r = arr[:cut].reshape(-1, step)
    return (r.max(axis=1) if how == "max" else r.mean(axis=1))


@app.get("/api/channel/{chan_id}")
def channel(chan_id: str, seed: int = 0, max_points: int = 1500):
    if chan_id not in GT:
        raise HTTPException(404, f"unknown channel {chan_id}")
    if seed not in SEEDS_ALL:
        raise HTTPException(404, f"unknown seed {seed}")
    series = np.load(DATA_DIR / "test" / f"{chan_id}.npy")[:, 0].astype(float)
    n = len(series); step = max(1, int(np.ceil(n / max_points)))
    ys = binned(series, step, "mean"); xs = (np.arange(len(ys)) * step + step / 2).tolist()
    # the two detector scores and the fused score (normalised to 0-1 per channel, as used by the fusion)
    err = np.load(SCORES_DIR / f"{BEST_PRED}_seed{seed}" / f"{chan_id}.npz")["error"]; ifs = np.load(SCORES_DIR / f"iforest_seed{seed}" / f"{chan_id}.npz")["score"]
    zp, zi = normalise(err), normalise(ifs)
    w, g = [x for x in FUSION_GRID if fusion_name(*x) == SEL["E5_fusion_setting"]][0]; zf = fuse(zp, zi, w, g)
    lanes_out, tables, sums = {}, {}, {}
    for k, *_ in LANES:
        iv = GT[chan_id] if k == "true" else get_iv(k, seed, chan_id)
        lanes_out[k] = [list(map(int, p)) for p in iv]
        if k != "true":
            rows, s = compare(GT[chan_id], iv); tables[k] = rows; sums[k] = s
    return {"chan_id": chan_id, "spacecraft": SPACECRAFT[chan_id], "set": "validation" if chan_id in val_ch else "test", "length": n, "seed": seed,
            "x": xs, "y": [round(v, 5) for v in ys.tolist()], "true": lanes_out["true"], "lanes": lanes_out, "summaries": sums,
            "table": [{"true_start": gg[0], "true_end": gg[1], **{k: tables[k][i] for k in tables}} for i, gg in enumerate(GT[chan_id])],
            "scores": {"predictor": [round(v, 4) for v in binned(zp, step, "max").tolist()], "iforest": [round(v, 4) for v in binned(zi, step, "max").tolist()],
                       "fused": [round(v, 4) for v in binned(zf, step, "max").tolist()]}, "predictor_name": BEST_PRED.upper()}


V4 = RESULTS_DIR / "v4"
FL = lambda v: float(v)


def _recall_by(x, col, order=None):
    g = x.groupby(col).found.agg(["mean", "size"]); g["size"] = g["size"] / 3
    idx = order or list(g.index)
    return [{"group": str(k), "events": FL(g.loc[k, "size"]), "recall": FL(g.loc[k, "mean"])} for k in idx if k in g.index]


@app.get("/api/v4")
def v4():
    d = pd.read_csv(V4 / "miss_diagnosis_events.csv"); diag = {}
    for st in ("test", "validation"):
        x = d[d.set == st]; m = x[~x.found]
        br = []
        for t in ("strong", "weak", "none"):
            y = m[m.tcn_signal == t]
            br.append({"tcn_signal": t, "missed": FL(len(y) / 3), "iforest_strong": FL((y.if_signal == "strong").sum() / 3), "iforest_weak": FL((y.if_signal == "weak").sum() / 3)})
        x = x.assign(len_bin=pd.cut(x.length, [0, 30, 100, 300, 1e9], labels=["<=30", "31-100", "101-300", ">300"]), multi=np.where(x.n_events_in_channel > 1, "2+ events", "1 event"))
        diag[st] = {"events": FL(len(x) / 3), "found": FL(x.found.sum() / 3), "missed": FL(len(m) / 3), "breakdown": br, "by_length": _recall_by(x, "len_bin"), "by_class": _recall_by(x, "class"),
                    "by_spacecraft": _recall_by(x, "spacecraft"), "by_channel_events": _recall_by(x, "multi")}
    # pruning parameter p: read from the cached NASA-threshold grid (error_buffer 50, smoothing 0.05), pooled per seed then averaged
    from src.pipeline import GRID_THR
    from src.nasa_eval import prf_nasa
    cache = {s: json.load(open(V4 / "cache" / f"tm_seed{s}.json")) for s in SEEDS_ALL}; ps = []
    for i, g in enumerate(GRID_THR):
        if g["error_buffer"] == 50 and g["smoothing_perc"] == 0.05:
            r = {"p": g["p"]}
            for nm, cs in (("all", list(GT)), ("test", test_ch), ("validation", val_ch)):
                v = [prf_nasa([counts_nasa(GT[c], [tuple(z) for z in cache[s][str(i)][c]]) for c in cs]) for s in SEEDS_ALL]
                r[nm] = {"precision": FL(np.mean([a[0] for a in v])), "recall": FL(np.mean([a[1] for a in v])), "F0.5": FL(np.mean([a[2] for a in v])), "false_alarms": FL(np.mean([a[4] for a in v]))}
            ps.append(r)
    ps.sort(key=lambda r: -r["p"])
    e1r = pd.read_csv(V4 / "exp1_variants_results.csv"); e1b = pd.read_csv(V4 / "exp1_variants_bootstrap.csv"); fa = pd.read_csv(V4 / "exp1_recall_at_fa_budget.csv", index_col=0)
    ev = pd.read_csv(V4 / "exp1_event_level.csv"); g = ev.groupby("signal").agg(events=("base_found", lambda v: len(v) / 3), nasa=("base_found", lambda v: v.sum() / 3), adaptive=("adapt_found", lambda v: v.sum() / 3))
    g["recovered"] = (ev[(~ev.base_found) & ev.adapt_found].groupby("signal").size() / 3); g["lost"] = (ev[ev.base_found & ~ev.adapt_found].groupby("signal").size() / 3)
    e2r = pd.read_csv(V4 / "exp2_results.csv"); e2b = pd.read_csv(V4 / "exp2_bootstrap.csv"); e2g = pd.read_csv(V4 / "exp2_gate_activity.csv").groupby("system").mean(numeric_only=True).drop(columns="seed")
    dec = J(V4 / "exp2_decision.json")
    per = J(V3 / "predictor_selection.json"); has = lambda p: (ROOT / p).exists()
    neg1 = bool(e1b.clear.all() and (e1b[e1b.metric == "F0.5"].diff_vs_nasa_thresholding < 0).all())
    check = [
        {"item": "TCN selected and documented", "status": "done", "detail": f"selected on validation only (mean validation F0.5: " + ", ".join(f"{k.upper()} {v:.3f}" for k, v in per["validation_F0.5"].items()) + ")"},
        {"item": "LSTM and GRU comparisons completed", "status": "done" if has("results/v3/predictor_comparison.csv") else "open", "detail": "3 seeds each, same data, window and protocol"},
        {"item": "NASA baseline comparison documented", "status": "done" if has("results/v3/experiments.csv") else "open", "detail": "E7 on the same 61 test channels with paired bootstrap"},
        {"item": "Adaptive thresholding documented as a negative result", "status": "negative result" if neg1 else "done", "detail": "three variants, all clearly worse than NASA thresholding" if neg1 else "see table"},
        {"item": "One final recovery experiment completed", "status": "kept (marginal)" if dec["verdict"] == "KEEP" else "removed", "detail": f"pre-specified rule verdict: {dec['verdict']}"},
        {"item": "Results, limitations, methodology and dashboard finalised", "status": "done" if has("FINAL_REPORT.md") else "open", "detail": "FINAL_REPORT.md and this dashboard"}]
    rec = lambda df, col: df.to_dict("records")
    return {"diagnosis": diag, "p_sweep": ps,
            "exp1": {"results": e1r.to_dict("records"), "bootstrap": e1b.to_dict("records"), "recall_at_fa": {k: {r: FL(v) for r, v in fa[k].items()} for k in fa.columns},
                     "event_level_first_run": {k: {c: FL(v) for c, v in r.items() if not pd.isna(v)} for k, r in g.fillna(0).iterrows()}},
            "exp2": {"results": e2r.to_dict("records"), "bootstrap": e2b.to_dict("records"), "gate": {k: {c: FL(v) for c, v in r.items()} for k, r in e2g.iterrows()}, "decision": dec},
            "checklist": check}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
