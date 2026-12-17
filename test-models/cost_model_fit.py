"""Least-squares fit  t(W) = a + b*W  of the report's Table 4 medians (ms) against the weight
count W = 63*C^2, for each script. b is reported in ns/weight. Data are transcribed from
Table 4 of the extended technical report (Windows, Ryzen 9 9950X3D)."""
import numpy as np, json
C = np.array([8, 16, 32, 64, 128, 256]); W = 63 * C**2
T = {
 "baseline (start-up only)":            [68.7, 69.6, 68.5, 70.2, 74.4, 88.7],
 "describe":                            [70.3, 70.1, 70.0, 72.1, 85.3, 137.3],
 "eight statistics and a histogram":    [70.9, 72.5, 74.5, 90.0, 154.7, 449.8],
 "prune 0.3 (global)":                  [71.1, 72.0, 72.5, 80.3, 120.9, 287.8],
 "quantize 0.01":                       [68.8, 70.1, 70.6, 73.5, 87.0, 139.0],
 "noise 0.01":                          [70.5, 71.4, 70.6, 72.5, 87.0, 141.0],
 "map soft threshold":                  [72.3, 81.1, 116.7, 257.8, 823.9, 3116.0],
 "map depth decay":                     [72.4, 74.5, 93.0, 162.9, 451.6, 1602.8],
 "keep then zero":                      [71.0, 74.7, 90.1, 150.2, 376.8, 1272.9],
 "per-out and per-kernel norms":        [69.6, 71.0, 74.8, 88.3, 159.2, 508.8],
 "reorder layers 0-5":                  [71.9, 70.8, 69.7, 72.5, 84.0, 133.0],
 "full cookbook script":                [70.2, 69.8, 73.7, 87.0, 146.3, 384.5],
}
rows = []
print(f"{'script':38} {'a (ms)':>8} {'b (ns/wt)':>10} {'R^2':>8} {'max |resid| ms':>15} {'pred C=256':>11} {'meas C=256':>11}")
for k, t in T.items():
    t = np.array(t); A = np.vstack([np.ones_like(W, dtype=float), W.astype(float)]).T
    (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
    pred = A @ np.array([a, b]); ss_res = ((t - pred) ** 2).sum(); ss_tot = ((t - t.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot; mr = np.abs(t - pred).max()
    rows.append((k, a, b * 1e6, r2, mr, pred[-1], t[-1]))
    print(f"{k:38} {a:8.1f} {b*1e6:10.1f} {r2:8.4f} {mr:15.1f} {pred[-1]:11.1f} {t[-1]:11.1f}")
# additional: fit through large sizes only (C>=64) to remove start-up-dominated points
print("\nslope using only C>=64 (ns/weight):")
for k, t in T.items():
    t = np.array(t)[3:]; w = W[3:].astype(float)
    b = np.polyfit(w, t, 1)[0] * 1e6; print(f"  {k:38} {b:8.1f}")
json.dump({r[0]: dict(a_ms=r[1], b_ns_per_weight=r[2], r2=r[3], max_resid_ms=r[4]) for r in rows}, open("cost_model_fit.json", "w"), indent=1)
# loop iterations: 100k vs 400k
t100 = np.array([79.1, 79.1, 79.2, 80.9, 83.8, 102.4]); t400 = np.array([110.6, 112.8, 111.3, 112.0, 116.2, 130.4])
per = (t400 - t100) / 300000 * 1e6
print("\nloop ns/iteration by size:", np.round(per, 1), "mean", round(per.mean(), 1))
