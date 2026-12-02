"""Why NASA's README F0.5 values cannot be re-derived from its own precision/recall."""
def fb(p, r, b): return (1 + b * b) * p * r / (b * b * p + r)
table = {"SMAP": (0.855, 0.855, 0.71), "MSL": (0.926, 0.694, 0.69), "Total": (0.875, 0.800, 0.71)}
print(f"{'':6}{'P':>7}{'R':>7}{'README F0.5':>13}{'std F0.5':>10}{'F1':>7}{'F2':>7}")
for k, (p, r, f) in table.items():
    print(f"{k:6}{p:7.3f}{r:7.3f}{f:13.2f}{fb(p, r, .5):10.3f}{fb(p, r, 1):7.3f}{fb(p, r, 2):7.3f}")
print("\nFor SMAP, P = R, so ANY F-beta equals P (0.855). The README's 0.71 therefore cannot be an F-beta of the listed P and R.\n"
      "It must come from different counts or an unstated convention. nasa_original/collect_nasa_results.py computes, from the\n"
      "original run, F0.5 from pooled counts AND the macro-average of per-channel F0.5, so the convention can be investigated.")
