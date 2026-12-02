"""Run: python tests/test_core.py"""
import sys; sys.path.insert(0, ".")
import numpy as np
from src.data import mask_to_intervals, intervals_to_mask
from src.metrics import counts_strict, iou
from src.nasa_eval import counts_nasa, fbeta
from src.detection import trim_intervals

assert mask_to_intervals(np.array([0, 1, 1, 0, 1], bool)) == [(1, 2), (4, 4)]
assert intervals_to_mask([(1, 2)], 5).tolist() == [False, True, True, False, False]
assert abs(iou((23, 24), (23, 25)) - 2 / 3) < 1e-9
# NASA event counting (as the original evaluate_sequences): 2nd hit on an already-found true seq is neither TP nor FP
assert counts_nasa([(10, 20), (50, 60)], [(15, 18), (16, 30), (100, 110)]) == {"tp": 1, "fp": 1, "fn": 1}
assert counts_nasa([(10, 20)], []) == {"tp": 0, "fp": 0, "fn": 1}
# strict one-to-one matching: the extra prediction on the same true interval IS a false positive
c = counts_strict([(10, 20), (50, 60)], [(12, 19), (14, 18), (100, 110)], 0.5)
assert (c["tp"], c["fp"], c["fn"]) == (1, 2, 1)
assert counts_strict([(10, 20)], [(0, 100)], 0.5)["tp"] == 0 and counts_strict([(10, 20)], [(0, 100)], 0.05)["tp"] == 1
assert abs(fbeta(0.875, 0.80) - 0.859) < 0.001
# trimming never changes the number of intervals and only shrinks them
from src.config import WINDOW
n = 400; score = np.zeros(n); score[200:230] = 5.0
med = np.zeros(n - WINDOW); mad = np.ones(n - WINDOW) * 0.1
out = trim_intervals([(150, 300), (350, 380)], score, (med, mad), 3)
assert out[0] == (200, 229) and out[1] == (350, 380)
print("all tests passed")
