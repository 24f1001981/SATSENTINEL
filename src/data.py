"""Loading and checking the NASA SMAP/MSL data."""
import ast
import numpy as np
import pandas as pd
from .config import DATA_DIR, VAL_FRACTION, SPLIT_SEED


def load_labels():
    """Read labeled_anomalies.csv. Intervals are [start, end] sample indices (inclusive)."""
    df = pd.read_csv(DATA_DIR / "labeled_anomalies.csv")
    # Data quirk found in the audit: P-2 appears twice (with slightly different intervals).
    # We keep the first row only. Also, the file T-10 has no row in the csv, so it has
    # no ground truth and is left out of all training/evaluation.
    df = df.drop_duplicates("chan_id", keep="first").reset_index(drop=True)
    df["intervals"] = df["anomaly_sequences"].apply(ast.literal_eval)
    return df


def get_intervals(labels, chan_id):
    row = labels[labels.chan_id == chan_id].iloc[0]
    return [tuple(x) for x in row.intervals]


def load_channel(chan_id):
    """Returns (train, test) arrays. Column 0 = telemetry, other columns = command/context."""
    train = np.load(DATA_DIR / "train" / f"{chan_id}.npy").astype(np.float32)
    test = np.load(DATA_DIR / "test" / f"{chan_id}.npy").astype(np.float32)
    return train, test


def validate_channel(chan_id):
    """Basic checks for one channel. Returns a dict (used by the audit script)."""
    train, test = load_channel(chan_id)
    return {
        "chan_id": chan_id,
        "train_len": len(train),
        "test_len": len(test),
        "train_features": train.shape[1],
        "test_features": test.shape[1],
        "features_match": train.shape[1] == test.shape[1],
        "nan_count": int(np.isnan(train).sum() + np.isnan(test).sum()),
        "inf_count": int(np.isinf(train).sum() + np.isinf(test).sum()),
        "min_value": float(min(train.min(), test.min())),
        "max_value": float(max(train.max(), test.max())),
    }


def intervals_to_mask(intervals, n):
    mask = np.zeros(n, dtype=bool)
    for s, e in intervals:
        mask[s : e + 1] = True
    return mask


def mask_to_intervals(mask):
    """Group consecutive True values into [start, end] intervals (inclusive)."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, dtype=int), [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def split_channels(labels):
    """Fixed split: some channels for validation (tuning), the rest for final testing.
    Same split is used for every model, so comparisons are fair."""
    ids = sorted(labels.chan_id.tolist())
    rng = np.random.RandomState(SPLIT_SEED)
    rng.shuffle(ids)
    n_val = int(round(len(ids) * VAL_FRACTION))
    return sorted(ids[:n_val]), sorted(ids[n_val:])
