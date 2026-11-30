"""Fit a 64-channel elevation table per uniform-beam TruckScenes lidar (TOP_FRONT/TOP_LEFT/TOP_RIGHT/REAR) from the
exported sweeps (sensor frame): elevation histogram peaks -> linear fit elev = a + b*k -> 64 channels covering the
observed range. Also reports how many points fall outside the table and the per-point distance to the nearest channel.
usage: python -I fit_elev.py <export_dir> <out_json>"""
import glob
import json
import sys

import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
res = {}
for ch in ["LIDAR_TOP_FRONT", "LIDAR_TOP_LEFT", "LIDAR_TOP_RIGHT", "LIDAR_REAR"]:
    el = []
    for f in sorted(glob.glob(f"{D}/lidar/{ch}_*.npy"))[::3]:
        p = np.load(f)[:, :3]
        r = np.linalg.norm(p, axis=1)
        el.append(np.degrees(np.arcsin(p[r > 3, 2] / r[r > 3])))
    el = np.concatenate(el)
    h, e = np.histogram(el, bins=np.arange(-60, 60, 0.02))
    c = 0.5 * (e[1:] + e[:-1])
    thr = 0.02 * h.max()
    pk = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > thr]
    groups = []
    for i in pk:
        if groups and c[i] - groups[-1][-1][0] < 0.5:
            groups[-1].append((c[i], h[i]))
        else:
            groups.append([(c[i], h[i])])
    peaks = np.array([sum(x * w for x, w in g) / sum(w for _, w in g) for g in groups])
    b0 = np.median(np.diff(peaks))
    k = np.round((peaks - peaks[0]) / b0)
    b, a = np.polyfit(k, peaks, 1)
    lo, hi = np.percentile(el, 0.05), np.percentile(el, 99.95)
    kc = round(((lo + hi) / 2 - a) / b)
    ks = np.arange(kc - 32, kc + 32)
    table = a + b * ks
    # snap table entries to detected peaks where one is within 0.4 * b (keeps the real beam angles)
    for i, v in enumerate(table):
        j = np.argmin(np.abs(peaks - v))
        if abs(peaks[j] - v) < 0.4 * b:
            table[i] = peaks[j]
    out_lo, out_hi = (el < table[0] - b / 2).mean(), (el > table[-1] + b / 2).mean()
    d = np.abs(el[:, None] - table[None, :]).min(1)
    print(f"{ch}: {len(peaks)} peaks, fit spacing {b:.3f} deg, table {table[0]:.2f}..{table[-1]:.2f}, points outside "
          f"{100 * (out_lo + out_hi):.3f}% , |elev - nearest channel| median {np.median(d):.3f} p99 {np.percentile(d, 99):.3f}")
    res[ch] = dict(elevations=[float(x) for x in table], azimuth_resolution=360.0 / 1024)
json.dump(res, open(OUT, "w"), indent=1)
print("written", OUT)
