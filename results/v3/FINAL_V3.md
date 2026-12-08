# SATSENTINEL 3.0 - final comparison

61 test channels, one evaluation code for all systems. Mean ± std over 3 seeds; paired bootstrap (1000 resamples over channels).

| ID | System | Precision | Recall | F0.5 | Mean IoU | False alarms |
|---|---|---|---|---|---|---|
| E1 | Original LSTM-based SATSENTINEL (thresholding + trimming) | 0.891 ± 0.034 | 0.494 ± 0.033 | 0.766 ± 0.008 | 0.215 ± 0.024 | 5.000 ± 2.000 |
| E2 | GRU predictor (same pipeline as E1) | 0.804 ± 0.074 | 0.494 ± 0.000 | 0.714 ± 0.046 | 0.215 ± 0.007 | 10.000 ± 4.359 |
| E3 | TCN predictor (same pipeline as E1) | 0.918 ± 0.035 | 0.539 ± 0.038 | 0.804 ± 0.019 | 0.229 ± 0.023 | 4.000 ± 2.000 |
| E4 | Isolation Forest alone (fusion weight 0, predictor-error units, trimming on) | 0.779 ± 0.092 | 0.272 ± 0.077 | 0.552 ± 0.048 | 0.080 ± 0.028 | 7.000 ± 4.359 |
| E5 | TCN + Isolation Forest, w=0.50, adaptive g=2 (no refinement) | 0.788 ± 0.051 | 0.502 ± 0.057 | 0.705 ± 0.013 | 0.202 ± 0.024 | 11.333 ± 4.933 |
| E6 | E5 + boundary refinement (trimming only if it helps on validation) | 0.788 ± 0.051 | 0.502 ± 0.057 | 0.705 ± 0.013 | 0.209 ± 0.035 | 11.333 ± 4.933 |
| E7 | Original NASA Telemanom | 0.770 | 0.704 | 0.756 | 0.269 | 17.000 |
| E3c | Control: TCN alone on the fusion score path (weight 1, trimming on) | 0.837 ± 0.071 | 0.461 ± 0.038 | 0.717 ± 0.034 | 0.189 ± 0.020 | 7.667 ± 4.619 |
| E5R | Recall-oriented operating point of E5 (w=0.50, adaptive g=2) | 0.720 ± 0.010 | 0.551 ± 0.014 | 0.679 ± 0.011 | 0.223 ± 0.005 | 17.333 ± 0.577 |
| E6R | Recall-oriented operating point of E6 | 0.720 ± 0.010 | 0.551 ± 0.014 | 0.679 ± 0.011 | 0.230 ± 0.017 | 17.333 ± 0.577 |
| A-E1 | Ablation: LSTM, detection only (no trimming) | 0.891 ± 0.034 | 0.494 ± 0.033 | 0.766 ± 0.008 | 0.186 ± 0.021 | 5.000 ± 2.000 |
| A-E2 | Ablation: GRU, detection only (no trimming) | 0.804 ± 0.074 | 0.494 ± 0.000 | 0.714 ± 0.046 | 0.195 ± 0.009 | 10.000 ± 4.359 |
| A-E3 | Ablation: TCN, detection only (no trimming) | 0.918 ± 0.035 | 0.539 ± 0.038 | 0.804 ± 0.019 | 0.200 ± 0.024 | 4.000 ± 2.000 |

## Which component helped? (A minus B, 95% bootstrap interval)

| Comparison | F0.5 | Recall | Precision | Mean IoU | False alarms |
|---|---|---|---|---|---|
| GRU vs LSTM predictor (E2 vs E1) | -0.053 [-0.110, +0.002]  | +0.000 [-0.043, +0.043]  | -0.087 [-0.157, -0.016] * | +0.000 [-0.025, +0.028]  | +5.000 [+1.325, +9.333] * |
| TCN vs LSTM predictor (E3 vs E1) | +0.037 [+0.005, +0.073] * | +0.045 [+0.004, +0.086] * | +0.027 [-0.014, +0.071]  | +0.014 [-0.007, +0.037]  | -1.000 [-3.333, +1.333]  |
| Isolation Forest alone vs TCN alone (same score path) (E4 vs E3c) | -0.165 [-0.306, -0.036] * | -0.189 [-0.322, -0.049] * | -0.057 [-0.213, +0.103]  | -0.109 [-0.173, -0.045] * | -0.667 [-7.333, +5.667]  |
| FUSION EFFECT: fused vs TCN alone (same score path) (E5 vs E3c) | -0.012 [-0.083, +0.042]  | +0.041 [-0.025, +0.103]  | -0.048 [-0.134, +0.023]  | +0.013 [-0.030, +0.054]  | +3.667 [-0.333, +8.000]  |
| Fused (detection only) vs TCN system E3 (E5 vs E3) | -0.099 [-0.170, -0.035] * | -0.037 [-0.133, +0.046]  | -0.130 [-0.208, -0.052] * | -0.027 [-0.089, +0.023]  | +7.333 [+3.000, +12.675] * |
| REFINEMENT EFFECT: with vs without boundary refinement (E6 vs E5) | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.007 [-0.010, +0.026]  | +0.000 [+0.000, +0.000]  |
| Trimming effect on TCN system (E3 vs A-E3) | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.029 [-0.003, +0.066]  | +0.000 [+0.000, +0.000]  |
| Trimming effect on LSTM system (E1 vs A-E1) | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.000 [+0.000, +0.000]  | +0.029 [-0.008, +0.074]  | +0.000 [+0.000, +0.000]  |
| Final fused system vs original SATSENTINEL (E6 vs E1) | -0.062 [-0.131, +0.005]  | +0.008 [-0.095, +0.099]  | -0.103 [-0.181, -0.031] * | -0.005 [-0.067, +0.044]  | +6.333 [+2.333, +11.342] * |
| Recall-oriented final vs original SATSENTINEL (E6R vs E1) | -0.088 [-0.167, -0.011] * | +0.058 [-0.060, +0.174]  | -0.171 [-0.251, -0.095] * | +0.015 [-0.053, +0.079]  | +12.333 [+7.000, +19.333] * |
| Original SATSENTINEL vs NASA (E1 vs E7) | +0.010 [-0.076, +0.106]  | -0.210 [-0.321, -0.095] * | +0.121 [+0.020, +0.237] * | -0.054 [-0.128, +0.014]  | -12.000 [-21.000, -4.000] * |
| TCN system vs NASA (E3 vs E7) | +0.048 [-0.034, +0.133]  | -0.165 [-0.264, -0.064] * | +0.148 [+0.053, +0.252] * | -0.040 [-0.110, +0.025]  | -13.000 [-22.333, -5.000] * |
| Final fused system vs NASA (E6 vs E7) | -0.051 [-0.158, +0.052]  | -0.202 [-0.310, -0.096] * | +0.018 [-0.101, +0.152]  | -0.060 [-0.121, -0.005] * | -5.667 [-15.667, +4.000]  |
| Recall-oriented final vs NASA (E6R vs E7) | -0.077 [-0.176, +0.027]  | -0.152 [-0.272, -0.034] * | -0.050 [-0.163, +0.078]  | -0.039 [-0.101, +0.020]  | +0.333 [-10.333, +11.000]  |

`*` = the interval excludes 0 (a clear difference). Everything else is no clear difference.
