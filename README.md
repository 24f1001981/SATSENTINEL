# SATSENTINEL vs NASA Telemanom - results + dashboard

Spacecraft telemetry anomaly detection on NASA SMAP/MSL. A small LSTM + tuned NASA thresholding + boundary trimming (SATSENTINEL) is compared with the
ORIGINAL NASA Telemanom code on the same 61 held-out channels, with the same labels and the same evaluation code.

## Run the dashboard (3 commands)
```
pip install -r requirements.txt
python -m uvicorn backend.main:app --port 8000
# open http://127.0.0.1:8000
```
Python 3.10+. No torch, GPU or internet needed (Chart.js is bundled in `frontend/vendor/`).

## What the dashboard shows
- **Headline result** - what is significantly better / worse / not clearly different, generated from the data.
- **Final comparison table** - 8 metrics, NASA vs SATSENTINEL (mean ± std over 3 seeds), change with 95% bootstrap interval, verdict.
- **Detection quality** chart and a **"Where SATSENTINEL is stronger"** panel: 71% fewer false alarms, higher precision, fewer channels with false alarms, higher strict-interval F0.5 (each computed from the saved predictions; the price, lower recall, is stated under the panel).
- **False alarms**, **channels with at least one false alarm** and **stability across 3 seeds** charts.
- **Channel viewer** - 19 selected channels (16 test, 3 validation, labelled). Telemetry with the true anomaly, NASA's prediction and SATSENTINEL's prediction as coloured lanes, plus a per-anomaly table (found/missed, IoU, start/end error).
- **Dataset** summary. (Study limits are listed in the "Limits" section below, not on the page.)

## Architecture (end to end)
`data/nasa` + NASA original run (Colab, `nasa_original/`) + SATSENTINEL scripts (`scripts/`) -> `results/` (CSV/JSON) -> **FastAPI** (`backend/main.py`: `/api/summary`, `/api/seeds`, `/api/overview`, `/api/strengths`, `/api/channels`, `/api/channel/{id}?seed=`) -> **Chart.js** page (`frontend/`).

`python run_pipeline.py` re-creates the comparison tables from the saved predictions (about 3-4 minutes; verified to give identical results). `--serve` also starts the dashboard; `--retrain` also retrains SATSENTINEL (needs torch, about 20 minutes).
Tests: `python tests/test_core.py`, `python tests/test_api.py`.

## Final answer (honest)
**No clear overall win. A trade-off:** SATSENTINEL has significantly higher precision and significantly fewer false alarms, significantly lower recall,
and no statistically clear difference on F0.5 (the primary metric), strict-interval F0.5, mean IoU, or start/end boundary errors.
Note: NASA is ahead on average on mean IoU, start error and end error (not significant); SATSENTINEL is ahead on average on F0.5 and strict F0.5 (not significant).

### Final comparison table

| Metric | NASA | SATSENTINEL | Change vs NASA [95% CI] | Verdict |
|---|---|---|---|---|
| precision | 0.770 | 0.891 ± 0.034 | +0.121 [+0.015, +0.236] | SATSENTINEL significantly better |
| recall | 0.704 | 0.494 ± 0.033 | -0.209 [-0.320, -0.100] | SATSENTINEL significantly worse |
| F0.5 | 0.756 | 0.766 ± 0.008 | +0.009 [-0.080, +0.103] | no clear difference (SATSENTINEL ahead on average) |
| strict_F0.5_iou0.5 | 0.210 | 0.310 ± 0.021 | +0.098 [-0.016, +0.216] | no clear difference (SATSENTINEL ahead on average) |
| mean_iou | 0.269 | 0.215 ± 0.024 | -0.054 [-0.125, +0.013] | no clear difference (NASA ahead on average) |
| start_error | 130.328 | 173.112 ± 112.251 | +44.313 [-63.426, +186.692] | no clear difference (NASA ahead on average) |
| end_error | 482.931 | 579.095 ± 23.895 | +96.326 [-36.314, +271.123] | no clear difference (NASA ahead on average) |
| false_alarms | 17.000 | 5.000 ± 2.000 | -12.076 [-21.000, -3.667] | SATSENTINEL significantly better |

F0.5: P(SATSENTINEL > NASA) in the bootstrap = 0.58.


Same 61 test channels (81 true anomalies); SATSENTINEL = mean ± std over 3 training seeds; paired bootstrap over channels (2000 resamples).
"Significantly" = the 95% interval of (SATSENTINEL - NASA) excludes 0. Full tables: `results/FINAL_CONCLUSION.md` / `.csv`.
With 81 test anomalies the F0.5 interval is about ±0.09 wide, so a +0.009 difference cannot be demonstrated on this data.

## What was done
1. **Data audit** (`scripts/01`): 81 labelled channels, 104 anomalies in the 61/20 split design; quirks: P-2 listed twice, T-10 unlabeled.
2. **NASA baseline = ORIGINAL code, run on Colab** (`nasa_original/colab_run_nasa_and_compare.ipynb`): original Keras code at commit 2e6c5b6 on modern TensorFlow;
   only the four `keras` import lines, one `.astype(int)` in errors.py, and the `train/predict` flags were changed (diffs in `results/nasa_original_run/`).
   Our evaluation reproduced NASA's own logged TP/FP/FN on 82/82 rows. All 82 rows: P 0.792, R 0.724, F0.5 0.777 (NASA's README: 0.875 / 0.80 / "0.71" - see below).
3. **SATSENTINEL**: small 2-layer LSTM predictor (window 50, hidden 32, 5 epochs) -> NASA's thresholding code with settings tuned on 20 validation channels
   -> boundary trimming tuned on validation IoU. 3 seeds. The 61 test channels were only measured.
4. **Final recall experiment** (`scripts/06`, rules fixed beforehand in `results/final_experiment_protocol.md`): select thresholding settings by highest validation recall
   subject to validation F0.5 >= NASA's validation F0.5 (0.841). Result: no less conservative setting qualified; all seeds kept the earlier settings, so results are unchanged. Tuning stopped, as agreed.
5. **Statistics** (`scripts/07`): paired bootstrap, verdict per metric, every metric reported including those where NASA wins.

## Reproduce
`python scripts/04_compare_head_to_head.py` (needs results/nasa_original_intervals.json, included) | `python scripts/07_final_conclusion.py` | `python tests/test_core.py`
To redo NASA's run: the Colab notebook `nasa_original/colab_run_nasa_and_compare.ipynb` (steps in `nasa_original/README_RUN.md`). To retrain SATSENTINEL: `scripts/02`, `03`, then `06`.

## About NASA's README F0.5 = 0.71
For SMAP, P = R = 85.5%, so every F-beta equals 0.855 (`scripts/05_f05_discrepancy.py`); the README's F0.5 cannot be derived from its P/R. On our reproduction the average of per-channel F0.5 is 0.709
(close to 0.71 for the total, but not for SMAP 0.743 vs 0.71 or MSL 0.638 vs 0.69), so the convention remains unconfirmed. Both systems here use the same standard F0.5 and the same evaluation code.

## Limits - state these in the report
- The test channels were inspected in earlier iterations and the decision to focus on recall was made after seeing test results; parameters were selected on validation channels only, but this is not a fresh holdout. Strong claims need new channels or independent data.
- 81 test anomalies = wide confidence intervals; validation has only 20 channels.
- SATSENTINEL uses a small predictor, so its differences come mostly from post-processing; NASA's run used modern TensorFlow, not the 2018 environment; our NASA reproduction is somewhat below NASA's published numbers.
- Boundary recovery is weak for both systems (end errors ~480-580 samples).

## Layout
`backend/` FastAPI | `frontend/` dashboard | `run_pipeline.py` | `src/` core code | `scripts/` 01 audit, 02 train, 03 tune+test, 04 head-to-head, 05 F0.5 check, 06 final recall experiment, 07 final conclusion |
`nasa_original/` tools + Colab notebook used for NASA's run | `telemanom_repro/` NASA's `errors.py` (one int cast) + licence | `results/` all outputs and evidence | `data/nasa/` | `tests/`
