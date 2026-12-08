# SATSENTINEL vs. NASA Telemanom

**Spacecraft Telemetry Anomaly Detection Benchmark & Interactive Dashboard**

SATSENTINEL evaluates a lightweight 2-layer LSTM predictor paired with validation-tuned dynamic thresholding and boundary trimming against the **original NASA Telemanom** implementation on NASA SMAP and MSL spacecraft telemetry. Both models are evaluated on the exact same 61 held-out test channels (81 true anomalies) using identical ground-truth labels and evaluation code.

---

## Quickstart: Run the Dashboard

No PyTorch, GPU, or internet connection is required to run the dashboard (`Chart.js` is bundled locally in `frontend/vendor/`).

```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --port 8000
```

Open <http://127.0.0.1:8000> in your browser. (Requires Python 3.10+)

---

## Key Contributions

- **Controlled Head-to-Head Benchmark:** Compares SATSENTINEL directly against NASA's original Keras codebase (commit `2e6c5b6`) across 61 held-out channels (81 anomalies) with identical labels and scoring logic.
- **Dataset Audit & Baseline Verification:** Audited 81 labelled channels (104 anomalies across a 61 test / 20 validation split), flagging dataset quirks (duplicate `P-2` listing, unlabeled `T-10`). Reproduced NASA's logged TP/FP/FN counts across 82/82 rows.
- **Precision-Focused Post-Processing:** Combines a compact LSTM predictor with validation-tuned NASA thresholding and IoU-optimized boundary trimming, reducing false alarms by 71% (17.0 → 5.0 ± 2.0) and boosting precision by +0.121.
- **Statistical Rigor & Preregistered Protocol:** Reports mean ± std across 3 training seeds alongside 95% paired channel-level bootstrap confidence intervals (2,000 resamples) over 8 metrics. Includes a pre-committed recall-recovery experiment (`scripts/06`) under strict validation constraints.
- **Offline Interactive Dashboard:** Self-contained FastAPI + Chart.js web app for inspecting channel telemetry lanes, anomaly IoU overlap, false alarm distribution, and multi-seed stability.

---

## Tech Stack & Architecture

### Pipeline Flow

```text
data/nasa + nasa_original/ + scripts/01–07  ──▶  results/ (CSV/JSON)  ──▶  FastAPI (backend/)  ──▶  Chart.js UI (frontend/)
```

| Layer | Stack & Components |
|---|---|
| **Models** | Python 3.10+, PyTorch (SATSENTINEL 2-layer LSTM: window 50, hidden 32, 5 epochs), Keras / TensorFlow (NASA Telemanom baseline) |
| **Statistics** | NumPy, Pandas, paired bootstrap resampling (2,000 iterations across 61 channels, 3 seeds) |
| **Backend** | FastAPI, Uvicorn (`/api/summary`, `/api/seeds`, `/api/overview`, `/api/strengths`, `/api/channels`, `/api/channel/{id}?seed=`) |
| **Frontend** | HTML5, CSS3, JavaScript, Chart.js (offline-bundled in `frontend/vendor/`) |
| **Testing & Colab** | `run_pipeline.py`, `tests/test_core.py`, `tests/test_api.py`, Google Colab (`nasa_original/colab_run_nasa_and_compare.ipynb`) |

---

## Experimental Results

### Summary Verdict

**No clear overall winner — an operational precision-recall trade-off:**

- **SATSENTINEL** wins significantly on **Precision** (+0.121) and **False Alarm** reduction (−71%, from 17 to 5).
- **NASA Telemanom** wins significantly on **Recall** (0.704 vs. 0.494).
- No statistically clear difference on $F_{0.5}$ (primary metric), Strict $F_{0.5}$ ($\text{IoU} \ge 0.5$), Mean IoU, or Start/End Boundary Errors.

### Head-to-Head Comparison (61 Test Channels, 81 True Anomalies)

| Metric | NASA | SATSENTINEL (3 Seeds) | Change vs. NASA [95% CI] | Statistical Verdict |
|---|---|---|---|---|
| Precision | 0.770 | 0.891 ± 0.034 | +0.121 [+0.015, +0.236] | SATSENTINEL significantly better |
| Recall | 0.704 | 0.494 ± 0.033 | −0.209 [−0.320, −0.100] | SATSENTINEL significantly worse |
| $F_{0.5}$ (Primary) | 0.756 | 0.766 ± 0.008 | +0.009 [−0.080, +0.103] | No clear difference ($P(\text{SAT} > \text{NASA}) = 0.58$) |
| Strict $F_{0.5}$ ($\text{IoU} \ge 0.5$) | 0.210 | 0.310 ± 0.021 | +0.098 [−0.016, +0.216] | No clear difference (SATSENTINEL ahead on avg) |
| Mean IoU | 0.269 | 0.215 ± 0.024 | −0.054 [−0.125, +0.013] | No clear difference (NASA ahead on avg) |
| Start Error | 130.328 | 173.112 ± 112.251 | +44.313 [−63.426, +186.692] | No clear difference (NASA ahead on avg) |
| End Error | 482.931 | 579.095 ± 23.895 | +96.326 [−36.314, +271.123] | No clear difference (NASA ahead on avg) |
| False Alarms | 17.000 | 5.000 ± 2.000 | −12.076 [−21.000, −3.667] | SATSENTINEL significantly better |

> "Significantly" indicates that the 95% paired bootstrap confidence interval of $(\text{SATSENTINEL} - \text{NASA})$ excludes 0. Full tables are available in `results/FINAL_CONCLUSION.md` and `results/FINAL_CONCLUSION.csv`.

---

## Methodology Overview

1. **Data Audit (`scripts/01`):** Verified 81 labelled channels (104 anomalies) split into 20 validation and 61 held-out test channels; documented the `P-2` duplication and unlabeled `T-10`.
2. **NASA Original Run (`nasa_original/`):** Executed NASA's original Keras code on Colab with minimal compatibility edits (4 `keras` imports, one `.astype(int)` cast in `errors.py`, and train/predict flags; diffs saved in `results/nasa_original_run/`).
3. **SATSENTINEL Training & Tuning (`scripts/02`, `scripts/03`):** Trained a 2-layer LSTM across 3 seeds and tuned thresholding + boundary trimming exclusively on the 20 validation channels.
4. **Pre-Registered Recall Experiment (`scripts/06`):** Tested relaxing thresholds to maximize validation recall subject to $\text{Val } F_{0.5} \ge 0.841$ (NASA's validation score), governed by `results/final_experiment_protocol.md`. No less conservative setting qualified, so the original tuned parameters were preserved.
5. **Statistical Evaluation (`scripts/04`, `scripts/07`):** Computed paired channel-level bootstrap intervals across all 8 metrics.

### Note on NASA's README $F_{0.5} = 0.71$

NASA's original README lists SMAP Precision = 85.5%, Recall = 85.5%, and $F_{0.5} = 0.71$ (overall $P=0.875$, $R=0.80$, $F_{0.5}=0.71$). Mathematically, $P = R = 0.855$ yields $F_\beta = 0.855$ for any $\beta$ (`scripts/05_f05_discrepancy.py`).

On our verified reproduction (all 82 rows: $P=0.792$, $R=0.724$, $F_{0.5}=0.777$), the macro-average of per-channel $F_{0.5}$ is 0.709 overall, though SMAP (0.743 vs. 0.71) and MSL (0.638 vs. 0.69) still differ. Both systems in this repository are evaluated using the exact same standard micro-$F_{0.5}$ code.

---

## Dashboard Features

- **Headline Result & Comparison Table:** Auto-generated statistical verdicts and 95% bootstrap confidence intervals across all 8 metrics.
- **Detection Quality & Strengths Panel:** Highlights the 71% drop in false alarms, higher precision, fewer channels with false alarms, and higher strict-interval $F_{0.5}$, alongside the recall trade-off.
- **Stability & False Alarm Charts:** Visualizes false alarm counts, affected channels, and variance across 3 random seeds.
- **Interactive Channel Viewer:** Inspects 19 curated channels (16 test, 3 validation) with overlaid ground-truth, NASA, and SATSENTINEL prediction lanes plus per-anomaly IoU and start/end error tables.

---

## Reproducing Results & Running Tests

```bash
# Regenerate all comparison tables from saved predictions (~3-4 mins)
python run_pipeline.py

# Regenerate tables and launch the dashboard
python run_pipeline.py --serve

# Retrain SATSENTINEL from scratch (requires PyTorch, ~20 mins) and run pipeline
python run_pipeline.py --retrain

# Run individual comparison and statistical scripts
python scripts/04_compare_head_to_head.py
python scripts/07_final_conclusion.py

# Run unit and API tests
python tests/test_core.py
python tests/test_api.py
```

To re-run the NASA baseline from scratch, follow `nasa_original/README_RUN.md` using `nasa_original/colab_run_nasa_and_compare.ipynb`.

---

## Limitations

- **Holdout Contamination:** Test channels were inspected during earlier iterations and the recall experiment was designed after viewing initial test results. Although parameters were selected strictly on validation channels, the 61 test channels are not a fresh blind holdout; new telemetry datasets are needed for stronger claims.
- **Statistical Power:** With 81 test anomalies and 20 validation channels, the 95% confidence interval for $F_{0.5}$ is ~$\pm 0.09$ wide, meaning small differences (+0.009) cannot be statistically distinguished.
- **Model Capacity & Environment:** SATSENTINEL uses a small 2-layer LSTM, so performance differences stem primarily from post-processing rather than sequence modeling. NASA's baseline ran on modern TensorFlow rather than its 2018 environment, scoring slightly below NASA's published figures.
- **Boundary Localization:** Both systems exhibit high end-boundary errors (~480–580 samples) when pinpointing anomaly resolution.

---

## Repository Structure

```text
├── backend/            # FastAPI server and REST endpoints
├── data/nasa/          # NASA SMAP/MSL telemetry dataset and labels
├── frontend/           # HTML/JS/CSS dashboard with offline Chart.js bundle
├── nasa_original/      # Colab notebook and scripts used for NASA baseline run
├── results/            # Saved predictions, CSV/JSON metrics, and statistical reports
├── scripts/            # 01 audit, 02 train, 03 tune+test, 04 compare, 05 F0.5 check, 06 recall exp, 07 conclusion
├── src/                # Core modeling, thresholding, and evaluation modules
├── telemanom_repro/    # NASA's original errors.py (with single int cast) + license
├── tests/              # Core logic and FastAPI endpoint test suites
└── run_pipeline.py     # End-to-end reproduction and server CLI
```
