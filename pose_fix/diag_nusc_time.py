"""nuScenes mini: the 3 front cameras are not exposed at the LiDAR / box time of a frame, but drivestudio uses ONE object pose per frame for all cameras.
For every frame of the 10 Hz sequence: time difference (camera image - frame time) per camera and what that means for moving objects: their displacement
along the box in image pixels (800x450) and metres = speed * dt; per speed group. (metadata only)"""
import json, os, sys
import numpy as np
H = os.path.expanduser("~"); D = f"{H}/gs/drivestudio/data/nuscenes/processed_10Hz/mini"; M = f"{H}/gs/data/nuscenes/raw/v1.0-mini"; L = lambda n: json.load(open(f"{M}/{n}.json"))
sys.path.insert(0, f"{H}/gs/drivestudio")
pose = {p["token"]: p for p in L("ego_pose")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; sen = {s["token"]: s["channel"] for s in L("sensor")}; sample = {s["token"]: s for s in L("sample")}
chs = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT"]; scenes = L("scene"); sd = L("sample_data"); lk = []
print("how drivestudio picks images for a 10 Hz frame: nearest in time (see nuscenes_preprocess). Time offsets below = image timestamp minus the frame's LiDAR timestamp (ms)")
for s in (5, 7):
    toks = {x["token"] for x in sample.values() if x["scene_token"] == scenes[s]["token"]}; by = {}
    for x in sd:
        if x["sample_token"] in toks: by.setdefault(sen[cal[x["calibrated_sensor_token"]]["sensor_token"]], []).append(x)
    keys = sorted([x for x in by["LIDAR_TOP"] if x["is_key_frame"]], key=lambda x: x["timestamp"]); kt = np.array([x["timestamp"] for x in keys]); N = 4
    ts = np.array([int(kt[i] + j * (kt[i + 1] - kt[i]) / (N + 1)) for i in range(len(kt) - 1) for j in range(N + 1)] + [kt[-1]])
    info = json.load(open(f"{D}/{s:03d}/instances/instances_info.json")); F = len(os.listdir(f"{D}/{s:03d}/lidar_pose")); print(f"\nscene {s}: {F} frames")
    E = {}
    for c, ch in enumerate(chs):
        v = sorted(by[ch], key=lambda x: x["timestamp"]); tv = np.array([x["timestamp"] for x in v]); off = []
        for f in range(F): i = int(np.argmin(np.abs(tv - ts[f]))); off.append((tv[i] - ts[f]) / 1e3)
        off = np.array(off); E[c] = off; print(f"  {ch:16s} offset to the uniform frame time: mean {off.mean():+6.1f} ms, std {off.std():4.1f}, |max| {np.abs(off).max():.1f} ms")
    spd, disp = [], []
    for k, o in info.items():
        fa = o["frame_annotations"]; T = {f: np.array(m) for f, m in zip(fa["frame_idx"], fa["obj_to_world"])}; fs = sorted(T)
        for f in fs:
            if f - 1 in T and f + 1 in T:
                v = (T[f + 1][:3, 3] - T[f - 1][:3, 3]) / 0.2; sp = np.linalg.norm(v[:2])
                if sp > 1: spd.append(sp); disp.append([sp * abs(E[c][f]) / 1e3 for c in range(3)])
    spd, disp = np.array(spd), np.array(disp)
    for lo, hi in ((1, 5), (5, 10), (10, 15), (15, 40)):
        m = (spd >= lo) & (spd < hi)
        if m.sum(): print(f"  objects moving {lo:2d}-{hi:2d} m/s ({m.sum():5d} frames): pose-vs-image error (m) per camera front / left / right: " + " / ".join(f"{np.mean(disp[m, c]):.2f} (p90 {np.percentile(disp[m, c], 90):.2f})" for c in range(3)))
