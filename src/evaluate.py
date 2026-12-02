"""ONE evaluation implementation used for BOTH systems (NASA original and SATSENTINEL): identical rules.
pred: dict chan_id -> list of (start, end) predicted intervals (inclusive sample indices).
Per-channel pieces are computed once (channel_parts) and then aggregated (aggregate), which also makes bootstrapping cheap."""
import numpy as np
from .metrics import channel_counts, summarise, counts_strict
from .nasa_eval import counts_nasa, prf_nasa

HIGHER_BETTER = ["precision", "recall", "F0.5", "strict_F0.5_iou0.5", "mean_iou"]
LOWER_BETTER = ["start_error", "end_error", "false_alarms"]
MAIN_METRICS = HIGHER_BETTER + LOWER_BETTER


def channel_parts(intervals, gt, n):
    return {"nasa": counts_nasa(gt, intervals), "st5": counts_strict(gt, intervals, 0.5),
            "st1": counts_strict(gt, intervals, 0.1), "full": channel_counts(n, gt, intervals)}


def aggregate(parts):
    p, r, f05, tp, fp, fn = prf_nasa([x["nasa"] for x in parts])
    st5 = prf_nasa([x["st5"] for x in parts]); st1 = prf_nasa([x["st1"] for x in parts])
    s = summarise([x["full"] for x in parts])
    return {"precision": p, "recall": r, "F0.5": f05, "strict_F0.5_iou0.5": st5[2], "mean_iou": s["mean_iou"],
            "start_error": s["start_error"], "end_error": s["end_error"], "false_alarms": fp,
            "strict_precision_iou0.5": st5[0], "strict_recall_iou0.5": st5[1], "strict_F0.5_iou0.1": st1[2],
            "events_found": tp, "events_total": tp + fn}


def evaluate_predictions(pred, chans, GT, N):
    return aggregate([channel_parts(pred[c], GT[c], N[c]) for c in chans])
