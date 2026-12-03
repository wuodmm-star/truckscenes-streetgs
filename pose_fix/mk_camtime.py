"""Write the DS_CAM_TIME json (gated cam_time patch in rigid.py / scene_graph.py): per image, capture time minus the frame time, in frame intervals.
drivestudio keeps ONE object pose per frame (annotations interpolated to the uniform 10 Hz time of the frame) but every image has its own capture time.
Same image choice as the preprocessing: the capture nearest to the uniform frame time.  Key "<local frame>_<cam>", local = frame index minus --start.
usage: python mk_camtime.py <nuscenes|truckscenes> <scene idx> <out json> [start] [end]"""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
H = os.path.expanduser("~"); NU = sys.argv[1] == "nuscenes"; s = int(sys.argv[2]); out = sys.argv[3]; lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0; hi = int(sys.argv[5]) if len(sys.argv) > 5 else -1
M = f"{H}/gs/data/nuscenes/raw/v1.0-mini" if NU else f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json"))
chs = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"] if NU else ["CAMERA_LEFT_FRONT", "CAMERA_RIGHT_FRONT"]
cal = {c["token"]: c for c in L("calibrated_sensor")}; sen = {x["token"]: x["channel"] for x in L("sensor")}; scene = L("scene")[s]; sample = L("sample"); toks = {x["token"] for x in sample if x["scene_token"] == scene["token"]}
kt = np.array(sorted(x["timestamp"] for x in sample if x["token"] in toks)); by = {}
for x in L("sample_data"):
    if x["sample_token"] in toks: by.setdefault(sen[cal[x["calibrated_sensor_token"]]["sensor_token"]], []).append(x["timestamp"])
D = f"{H}/gs/drivestudio/data/{sys.argv[1]}/processed_10Hz/mini/{s:03d}"; F = len(os.listdir(f"{D}/lidar_pose")); N = 4
ts = np.array([int(kt[i] + j * (kt[i + 1] - kt[i]) / (N + 1)) for i in range(len(kt) - 1) for j in range(N + 1)] + [kt[-1]])[:F]; assert len(ts) == F
iv = np.gradient(ts.astype(float)); frac, rep = {}, []
hi = F - 1 if hi < 0 else hi
for c, ch in enumerate(chs):
    v = np.array(sorted(by[ch])); off = []
    for f in range(lo, hi + 1):
        i = int(np.argmin(np.abs(v - ts[f]))); dt = (v[i] - ts[f]); frac[f"{f - lo}_{c}"] = round(float(dt / iv[f]), 4); off.append(dt / 1e3)
    off = np.array(off); rep.append(f"cam {c} {ch}: offset (ms) mean {off.mean():+.1f} std {off.std():.1f} |max| {np.abs(off).max():.1f}")
json.dump(dict(start=lo, end=hi, frac=frac), open(out, "w"), indent=1); print(f"{sys.argv[1]} scene {s}: {F} frames, interval {iv.mean() / 1e3:.1f} ms; wrote {len(frac)} images -> {out}\n  " + "\n  ".join(rep))
