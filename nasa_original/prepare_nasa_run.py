"""Prepare a clone of the ORIGINAL telemanom repo for the baseline run. Changes NOTHING about the model or thresholding.
  python nasa_original/prepare_nasa_run.py --repo /path/to/telemanom
What it does:
 1. copies our data (data/nasa/train, test) into <repo>/data/train, <repo>/data/test
 2. copies labeled_anomalies.csv (unchanged, all 82 rows) to <repo>/labeled_anomalies_all82.csv
 3. writes <repo>/labeled_anomalies_test61.csv = only the 61 SATSENTINEL test channels (optional separate run)
 4. sets ONLY `train: True` and `predict: True` in config.yaml (the shipped default re-uses stored predictions of a
    2018 run). No model, window, epoch, dropout or threshold setting is touched. A diff is printed and config.yaml.orig kept.
Optional: --compare-data DIR compares our arrays with the arrays of NASA's own data.zip (e.g. from its S3 link)."""
import argparse, json, shutil, sys, difflib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--compare-data"); a = ap.parse_args()
repo = Path(a.repo); assert (repo / "config.yaml").exists(), "not a telemanom repo"
for sub in ("train", "test"):
    (repo / "data" / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "data" / "nasa" / sub).glob("*.npy"):
        shutil.copy(f, repo / "data" / sub / f.name)
rows = pd.read_csv(ROOT / "data" / "nasa" / "labeled_anomalies.csv")
rows.to_csv(repo / "labeled_anomalies_all82.csv", index=False)
test61 = json.load(open(ROOT / "results" / "split.json"))["test"]
rows[rows.chan_id.isin(test61)].drop_duplicates("chan_id").to_csv(repo / "labeled_anomalies_test61.csv", index=False)
cfg = (repo / "config.yaml").read_text()
if not (repo / "config.yaml.orig").exists():
    (repo / "config.yaml.orig").write_text(cfg)
new = cfg.replace("train: False", "train: True").replace("predict: False", "predict: True")
(repo / "config.yaml").write_text(new)
print("".join(difflib.unified_diff(cfg.splitlines(True), new.splitlines(True), "config.yaml.orig", "config.yaml")))
print(f"label rows: all={len(rows)}, test61={len(rows[rows.chan_id.isin(test61)].drop_duplicates("chan_id"))}")
if a.compare_data:
    same = diff = 0
    for sub in ("train", "test"):
        for f in (ROOT / "data" / "nasa" / sub).glob("*.npy"):
            g = Path(a.compare_data) / sub / f.name
            if g.exists():
                if np.array_equal(np.load(f), np.load(g)): same += 1
                else: diff += 1; print("DIFFERENT:", sub, f.name)
    print(f"data comparison with NASA's files: identical={same}, different={diff}")
