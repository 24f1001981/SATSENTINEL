"""Phase 1: check every channel file and save results/dataset_audit.csv"""
import sys; sys.path.insert(0, ".")
import pandas as pd
from src.data import load_labels, validate_channel

labels = load_labels()
rows = [validate_channel(c) for c in labels.chan_id]
audit = pd.DataFrame(rows).merge(labels[["chan_id", "spacecraft", "num_values"]], on="chan_id")
audit["n_anomalies"] = labels.intervals.apply(len).values
audit["length_matches_csv"] = audit.test_len == audit.num_values
audit.to_csv("results/dataset_audit.csv", index=False)

import os
files = {f[:-4] for f in os.listdir("data/nasa/test")}
print("test files:", len(files), "| rows in csv:", len(pd.read_csv("data/nasa/labeled_anomalies.csv")),
      "| unique labelled channels:", len(labels))
print("files with no label (excluded):", sorted(files - set(labels.chan_id)))
print("channels used:", len(audit), "| SMAP:", (audit.spacecraft == "SMAP").sum(), "| MSL:", (audit.spacecraft == "MSL").sum())
print("total anomaly sequences:", audit.n_anomalies.sum())
print("feature dimensions:", audit.groupby("spacecraft").train_features.unique().to_dict())
print("train/test feature mismatch:", (~audit.features_match).sum())
print("NaN:", audit.nan_count.sum(), "| Inf:", audit.inf_count.sum())
print("value range:", audit.min_value.min(), "to", audit.max_value.max())
print("test length != csv num_values:", (~audit.length_matches_csv).sum())
