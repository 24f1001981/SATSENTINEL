# FINAL CONCLUSION - NASA Telemanom (original code) vs SATSENTINEL

Same 61 test channels, same labels, same evaluation code. SATSENTINEL = mean ± std over 3 seeds. Paired bootstrap over channels (2000 resamples).
Verdict uses the 95% interval of (SATSENTINEL - NASA): 'significantly' only if it excludes 0. Primary metric: F0.5 (declared in advance).

## SATSENTINEL v1 (earlier, F0.5-selected)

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

## SATSENTINEL v2 (final, recall-oriented)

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

## What the final experiment selected (validation only)

| Seed | Rule outcome | p | error_buffer | smoothing_perc | Val P | Val R | Val F0.5 |
|---|---|---|---|---|---|---|---|
| 0 | recall-oriented (floor met) | 0.25 | 50 | 0.05 | 1.000 | 0.652 | 0.904 |
| 1 | FALLBACK: no setting reached the floor; highest val F0.5 | 0.25 | 100 | 0.1 | 1.000 | 0.478 | 0.821 |
| 2 | recall-oriented (floor met) | 0.25 | 50 | 0.05 | 1.000 | 0.609 | 0.886 |

Floor used (NASA original F0.5 on the 20 validation channels): 0.841.