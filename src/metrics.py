"""Evaluation: point-wise, event-based, boundary and IoU metrics."""
import numpy as np
from sklearn.metrics import average_precision_score
from .data import intervals_to_mask


def overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


def iou(a, b):
    inter = overlap(a, b)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union


def channel_counts(n, gt, pred):
    """Raw counts for one channel (so they can be summed over many channels)."""
    g, p = intervals_to_mask(gt, n), intervals_to_mask(pred, n)
    c = {"tp": int((g & p).sum()), "fp": int((~g & p).sum()), "fn": int((g & ~p).sum())}

    # point-adjusted version (reported separately - it is more generous)
    pa = p.copy()
    for ev in gt:
        if any(overlap(ev, q) > 0 for q in pred):
            pa[ev[0] : ev[1] + 1] = True
    c.update({"pa_tp": int((g & pa).sum()), "pa_fp": int((~g & pa).sum()), "pa_fn": int((g & ~pa).sum())})

    # event metrics
    detected, start_err, end_err, ious = 0, [], [], []
    for ev in gt:
        cands = [q for q in pred if overlap(ev, q) > 0]
        if cands:
            detected += 1
            best = max(cands, key=lambda q: iou(ev, q))
            start_err.append(abs(best[0] - ev[0]))
            end_err.append(abs(best[1] - ev[1]))
            ious.append(iou(ev, best))
        else:
            ious.append(0.0)
    false_alarms = sum(1 for q in pred if not any(overlap(q, ev) > 0 for ev in gt))
    c.update({"events": len(gt), "events_detected": detected, "false_alarms": false_alarms,
              "pred_intervals": len(pred), "start_err": start_err, "end_err": end_err, "ious": ious})
    return c


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def summarise(counts_list):
    """Combine per-channel counts into one row of results."""
    tp = sum(c["tp"] for c in counts_list); fp = sum(c["fp"] for c in counts_list); fn = sum(c["fn"] for c in counts_list)
    p, r, f = prf(tp, fp, fn)
    pa = prf(sum(c["pa_tp"] for c in counts_list), sum(c["pa_fp"] for c in counts_list), sum(c["pa_fn"] for c in counts_list))
    ev = sum(c["events"] for c in counts_list)
    det = sum(c["events_detected"] for c in counts_list)
    s_err = [x for c in counts_list for x in c["start_err"]]
    e_err = [x for c in counts_list for x in c["end_err"]]
    ious = [x for c in counts_list for x in c["ious"]]
    return {
        "precision": p, "recall": r, "f1": f,
        "event_recall": det / ev if ev else 0.0,
        "events_detected": det, "events_total": ev,
        "false_alarms": sum(c["false_alarms"] for c in counts_list),
        "pred_intervals": sum(c["pred_intervals"] for c in counts_list),
        "start_error": float(np.mean(s_err)) if s_err else float("nan"),
        "end_error": float(np.mean(e_err)) if e_err else float("nan"),
        "mean_boundary_error": float(np.mean(s_err + e_err)) if s_err else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "pa_precision": pa[0], "pa_recall": pa[1], "pa_f1": pa[2],
    }


def mean_pr_auc(score_list, gt_list, n_list):
    """PR-AUC of the anomaly score, averaged over channels (does not depend on any threshold)."""
    vals = []
    for s, gt, n in zip(score_list, gt_list, n_list):
        y = intervals_to_mask(gt, n)
        if y.any():
            vals.append(average_precision_score(y, s))
    return float(np.mean(vals))


# ---------------- Strict one-to-one interval matching ----------------
def match_strict(gt, pred, tau):
    """Greedy one-to-one matching: candidate pairs with IoU >= tau are taken best-IoU first;
    every true interval and every predicted interval can be used at most once.
    Returns list of (gt_index, pred_index, iou)."""
    pairs = sorted(((iou(g, p), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred) if iou(g, p) >= tau and overlap(g, p) > 0),
                   key=lambda t: -t[0])
    used_g, used_p, out = set(), set(), []
    for v, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi); used_p.add(pi); out.append((gi, pi, v))
    return out


def counts_strict(gt, pred, tau):
    m = match_strict(gt, pred, tau)
    return {"tp": len(m), "fp": len(pred) - len(m), "fn": len(gt) - len(m),
            "start_err": [abs(pred[pi][0] - gt[gi][0]) for gi, pi, _ in m],
            "end_err": [abs(pred[pi][1] - gt[gi][1]) for gi, pi, _ in m],
            "ious": [v for _, _, v in m] + [0.0] * (len(gt) - len(m))}
