# SATSENTINEL 3.0

Hybrid framework: temporal predictor (LSTM / GRU / TCN) + Isolation Forest on window statistics + Adaptive Score Fusion + NASA thresholding + median/MAD boundary refinement.
Built as a controlled experiment (E1-E7): every component is tested alone and the dashboard reports what helped and what did not.

## Reproduce (each script is resumable)
    python scripts/08_train_predictors.py gru tcn                      # Phase 2: train alternative predictors (3 seeds)
    python scripts/09_evaluate_predictors.py verify                    # original LSTM must reproduce results/satsentinel exactly
    for m in gru tcn; do for s in 0 1 2; do python scripts/09_evaluate_predictors.py run $m $s; done; done
    python scripts/09_evaluate_predictors.py select                    # validation-only predictor selection + comparison table
    python scripts/10_isolation_forest.py                              # Phase 3
    python scripts/11_fusion.py grid && python scripts/11_fusion.py final   # Phases 4-5 (E4-E6)
    python scripts/12_final_comparison_v3.py                           # Phase 6: E1-E7, bootstrap, targets -> results/v3/FINAL_V3.md
    uvicorn backend.main:app --port 8000                               # Phase 7: dashboard at http://localhost:8000
The previous dashboard is kept in legacy_dashboard_v2/.

## Protocol (fixed before looking at test numbers)
* Split: 20 validation channels (all tuning/selection) and 61 test channels (measurement only). The test channels were inspected in earlier iterations, so this is not a fresh hold-out.
* Predictor selection: highest mean validation F0.5 over 3 seeds (LSTM is a candidate). Fusion setting: highest mean validation F0.5 among real fusions. Refinement is kept only if it beats "no trimming" on validation IoU.
* E1-E3 use the original thresholding code on raw predictions (27-point grid). Isolation Forest / fused scores are mapped into the predictor's error units so the original scale guards behave the same (6-point grid; this limits the fused system).
* A first fusion attempt on a unit-free 0-1 scale lost those guards (predictor alone: validation F0.5 0.700 vs 0.829 after the fix); kept in results/v3/fusion_unitfree_path.
* E5R/E6R: secondary recall-oriented operating point (highest validation recall with validation F0.5 >= NASA's validation F0.5).

## Results
See results/v3/FINAL_V3.md (all metrics, paired bootstrap, ablation) and results/v3/targets.csv.

## SATSENTINEL 4.0 (recall investigation) and final report
The 4.0 investigation (miss diagnosis, adaptive thresholding = negative result, one gated recovery experiment) is documented in **FINAL_REPORT.md**
(scripts 13-17, results in results/v4). Recommended system: TCN -> NASA thresholding -> pruning; the recovery module is optional and its gain is marginal.

## Dashboard
`uvicorn backend.main:app --port 8000` serves the simplified dashboard: NASA Telemanom vs SATSENTINEL v1 (LSTM), v2 (GRU) and the final v3 (TCN) - comparison table, comparison charts and a per-channel viewer.
The extended research dashboard (fusion, Isolation Forest, 4.0 experiments) is kept in `archive/dashboard_extended_3.0_4.0/`.
