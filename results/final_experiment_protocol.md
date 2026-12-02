# Final recall experiment - protocol fixed BEFORE running (one attempt, then stop)

Background: NASA original (61 test channels) F0.5 0.756 / P 0.770 / R 0.704. SATSENTINEL v1 F0.5 0.766 / P 0.891 / R 0.494.
Recall is the metric where v1 is clearly behind. This is the ONE experiment allowed to address it.

Frozen: the trained predictors (seeds 0,1,2), their prediction errors, the evaluation code, the 20/61 channel split, the trimming procedure.
Changed: ONLY how NASA's thresholding settings (p, error_buffer, smoothing_perc) are selected on the 20 validation channels.

Grid (54 settings): p in {0.01, 0.03, 0.05, 0.08, 0.13, 0.25} x error_buffer in {20, 50, 100} x smoothing_perc in {0.02, 0.05, 0.1}.
(Lower p = less pruning = less conservative thresholding.)

Selection rule, per seed, on VALIDATION channels only:
  floor = F0.5 of NASA's original run on the same 20 validation channels.
  1. keep every setting whose validation F0.5 >= floor;
  2. among them choose the highest validation recall (ties: higher F0.5, then fewer false positives);
  3. if no setting reaches the floor: use the highest validation F0.5 (and report that this happened).
Boundary trimming is then re-tuned on validation mean IoU exactly as before. The result is called SATSENTINEL v2 and is evaluated ONCE on the 61 test channels.

Statistics: paired bootstrap over test channels (2000 resamples, seed-mean of SATSENTINEL vs NASA).
Primary metric: F0.5. v2 counts as better than NASA on F0.5 only if the 95% interval lower bound is > 0.
All other metrics are secondary and reported with the same rule. v1 and v2 are both reported; nothing is dropped. No further tuning afterwards.

Known limit: the test channels were already seen in earlier steps, and the choice to focus on recall was made after seeing test results.
Parameter choices here use validation channels only, but this is not a fresh holdout.
protocol written 2026-12-01 17:21 UTC
