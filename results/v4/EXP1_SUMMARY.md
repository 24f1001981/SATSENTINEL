# SATSENTINEL 4.0 - Experiment 1: adaptive thresholding on the frozen TCN

Frozen: TCN architecture and the 3 trained seeds (same scores as 3.0). Detection stage only (no boundary trimming).
Selection: 5-fold channel cross-validation over all 81 channels (stratified by spacecraft, identical folds for every method); settings chosen on 4 folds by pooled F0.5, applied to the 5th.
Mean of 3 seeds; paired bootstrap over channels (1000 resamples).

| System | Channels | Precision | Recall | F0.5 | Mean IoU | False alarms | Events found |
|---|---|---|---|---|---|---|---|
| NASA thresholding (3.0 method) | all 81 | 0.904 | 0.564 | 0.806 | 0.195 | 6.3 | 58.7/104 |
| V1 local median/MAD | all 81 | 0.762 | 0.426 | 0.657 | 0.155 | 13.7 | 44.3/104 |
| V2 global median/MAD (control) | all 81 | 0.796 | 0.439 | 0.675 | 0.193 | 12.3 | 45.7/104 |
| V3 local lower-quartile baseline | all 81 | 0.722 | 0.365 | 0.604 | 0.168 | 14.7 | 38.0/104 |
| NASA thresholding (3.0 method) | 61 test | 0.892 | 0.539 | 0.788 | 0.197 | 5.3 | 43.7/81 |
| V1 local median/MAD | 61 test | 0.770 | 0.416 | 0.657 | 0.159 | 10.0 | 33.7/81 |
| V2 global median/MAD (control) | 61 test | 0.812 | 0.461 | 0.698 | 0.209 | 9.0 | 37.3/81 |
| V3 local lower-quartile baseline | 61 test | 0.725 | 0.374 | 0.610 | 0.182 | 11.7 | 30.3/81 |

All three variants are clearly worse than NASA thresholding on recall, precision, F0.5 and false alarms (bootstrap intervals exclude 0).
Best recall at a false-alarm budget (all 81 channels, descriptive): NASA is higher than every variant at FA <= 5, 10, 15, 20, 30 and 50.
Event level (first run, V1): of the events with a strong TCN error signal, NASA thresholding found 51.7 per seed, V1 found 38.0; V1 recovered 4.0 that NASA missed but lost 17.7 that NASA found.
Diagnosis of the lost events (V1): all 61 failed because the local z-peak stayed below the cut-off (median 3.08); they are long (median 532 samples vs 121 for all events; 52% over 300) -> baseline contamination. The global-baseline control (V2) did better than both local variants, so local adaptivity itself did not help.
Variants tried: V1 (first run, narrower grid), V1/V2/V3 (wider grid). Nothing else was tried.
