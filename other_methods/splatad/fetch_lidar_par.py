"""Fetch only the LiDAR sweeps that the v1 preprocess used for scene <S>, timeline frames F0..F1 (closest sweep of each of
the 6 lidars to each 10 Hz timeline time), from the public TruckScenes mini sensordata zip via HTTP range requests.
usage: python -I fetch_lidar.py <raw_root> <scene_idx> <F0> <F1>"""
import json, os, sys
import numpy as np
from remotezip import RemoteZip
R, S, F0, F1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
V = f"{R}/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{V}/{n}.json"))
LIDARS = ["LIDAR_LEFT", "LIDAR_RIGHT", "LIDAR_TOP_FRONT", "LIDAR_TOP_LEFT", "LIDAR_TOP_RIGHT", "LIDAR_REAR"]
sensor = {s["token"]: s for s in L("sensor")}
cal = {c["token"]: dict(c, channel=sensor[c["sensor_token"]]["channel"]) for c in L("calibrated_sensor")}
samples = {s["token"]: s for s in L("sample")}; scene = L("scene")[S]
keys, t = [], scene["first_sample_token"]
while t: keys.append(samples[t]); t = samples[t]["next"]
toks = {s["token"] for s in keys}; sds = {}
for x in L("sample_data"):
    if x["sample_token"] in toks: sds.setdefault(cal[x["calibrated_sensor_token"]]["channel"], []).append(x)
for v in sds.values(): v.sort(key=lambda x: x["timestamp"])
kts = [s["timestamp"] for s in keys]; N = 4  # same 10 Hz timeline as the v1 preprocess
ts = np.array([int(kts[i] + j * (kts[i + 1] - kts[i]) / (N + 1)) for i in range(len(kts) - 1) for j in range(N + 1)] + [kts[-1]], np.int64)
need = sorted({sds[ch][int(np.argmin(np.abs(np.array([x["timestamp"] for x in sds[ch]]) - ts[f])))]["filename"]
               for ch in LIDARS for f in range(F0, F1 + 1)})
print(len(ts), "timeline frames;", len(need), "lidar files needed")
url = "https://man-truckscenes.s3.amazonaws.com/release/mini/man-truckscenes_sensordata_v1.2-mini.zip"
import threading
from concurrent.futures import ThreadPoolExecutor
with RemoteZip(url) as z0:
    names = {n.split("man-truckscenes/", 1)[-1]: n for n in z0.namelist()}
    size = {n: z0.getinfo(names[n]).file_size for n in need}
ok = lambda n: os.path.exists(f"{R}/man-truckscenes/{n}") and os.path.getsize(f"{R}/man-truckscenes/{n}") == size[n]
todo = [n for n in need if not ok(n)]; print(len(todo), "to fetch", flush=True)
loc = threading.local(); done = [0]
def get(n):
    if not hasattr(loc, "z"): loc.z = RemoteZip(url)
    loc.z.extract(names[n], R); done[0] += 1
    if done[0] % 25 == 0: print(f"{done[0]}/{len(todo)}", flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(get, todo))
bad = [n for n in need if not ok(n)]
print("done; incomplete:", len(bad), bad[:3])
