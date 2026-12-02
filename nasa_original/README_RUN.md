# Running the ORIGINAL NASA Telemanom (Experiment A)

The repo pins Python 3.7 + TensorFlow 2.0.1 / Keras 2.3.1. The final run used Colab's modern TensorFlow (via tf_keras) with only the import lines changed - see colab_run_nasa_and_compare.ipynb and results/nasa_original_run/modeling_py.diff.
Training 81 channels x up to 35 epochs of an 80+80 LSTM with 250-step windows is slow on CPU (hours to days); a GPU is strongly recommended.

```
# 0. get the repo (easiest: run the Colab notebook, which does all of this). Manually: git clone https://github.com/khundman/telemanom && cd telemanom && git checkout 2e6c5b6 && and install its requirements

# 1. prepare (copies our data, writes label files, sets ONLY train/predict flags)
python nasa_original/prepare_nasa_run.py --repo /path/to/telemanom [--compare-data /path/to/nasa/data]

# 2. run the original system on all 82 label rows (unchanged config otherwise)
cd /path/to/telemanom && python example.py -l labeled_anomalies_all82.csv
#    -> results/<run_id>.csv, data/<run_id>/{models,y_hat,smoothed_errors}, data/logs/<run_id>.log

# 3. collect (back in the SATSENTINEL folder)
python nasa_original/collect_nasa_results.py --results /path/to/telemanom/results/<run_id>.csv
python scripts/04_compare_head_to_head.py
```
Keep: the config.yaml used, the log file, results CSV, and the pip freeze. Do NOT tune any parameter to improve the baseline.

## Cheap first check (no training)
The repo's default config has `train: False, predict: False, use_id: "2018-05-19_15.00.10"`, i.e. it re-uses stored models/predictions of a 2018 run
shipped inside NASA's own data bundle (verify after downloading it). Running `example.py` with the ORIGINAL config.yaml then reproduces
thresholding + evaluation from NASA's own predictions in minutes. This separates "does the original thresholding/evaluation reproduce?" from
"does retraining reproduce?". Collect it the same way (use a different results file name).

## Same 61 channels
One run on all 82 rows is enough: `collect_nasa_results.py` stores per-channel intervals, and `scripts/04` evaluates the 61 test channels listed in
`results/split.json` from them (P-2 appears twice in NASA's csv; the first row is used for the 61-channel comparison). `labeled_anomalies_test61.csv` is provided if you prefer a separate run.
