"""Where does the TruckScenes pose error come from? (CPU, metadata + LiDAR-refined poses, no image)
Truth for attitude CHANGES = the LiDAR-registered rig (processed_10Hz_licpntF vs the dataset poses in processed_10Hz). Gauge free: only differences over
DT frames, in the ego frame (roll about x forward, pitch about y left, yaw about z up).
  ego    = dataset ego_pose (what processed_10Hz uses)      chassis / cab = the IMU tables' absolute angles (100 Hz, interpolated)
Per scene and axis: slope and correlation of the candidate's changes on the LiDAR changes (1 / 1 = correct; -1 = sign flipped; 0 = missing), and for
the height: vertical displacement over DT frames of the LiDAR-refined path vs the dataset path.
usage: python diag_cause.py"""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot
H = os.path.expanduser("~"); M = f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json")); DT = 10
R0 = f"{H}/gs/drivestudio/data/truckscenes"; se = {s["token"]: s["channel"] for s in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}
scenes = L("scene"); sample = L("sample"); sd = L("sample_data"); pose = {p["token"]: p for p in L("ego_pose")}
imu = {}
for nm in ("cabin", "chassis"):
    r = L(f"ego_motion_{nm}"); t = np.array([x["timestamp"] for x in r]); o = np.argsort(t); imu[nm] = {k: (t[o], np.unwrap(np.array([x[k] for x in r])[o])) for k in ("roll", "pitch", "yaw")}
print(f"attitude changes over {DT} frames (1 s); slope / correlation of the candidate against the LiDAR-registered change")
allrows = {}
for s in (4, 3, 8, 6, 9, 2, 0):
    A, B = f"{R0}/processed_10Hz/mini/{s:03d}", f"{R0}/processed_10Hz_licpntF/mini/{s:03d}"
    toks = {x["token"] for x in sample if x["scene_token"] == scenes[s]["token"]}
    x0 = sorted([x for x in sd if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == "CAMERA_LEFT_FRONT"], key=lambda x: x["timestamp"])
    R_ec = Rot.from_quat(np.array(cal[x0[0]["calibrated_sensor_token"]]["rotation"])[[1, 2, 3, 0]]).as_matrix(); tt = np.array([x["timestamp"] for x in x0])
    keys = np.array(sorted(x["timestamp"] for x in sample if x["token"] in toks)); F = len(os.listdir(f"{A}/lidar_pose")); N = 4
    ts = np.array([int(keys[i] + j * (keys[i + 1] - keys[i]) / (N + 1)) for i in range(len(keys) - 1) for j in range(N + 1)] + [keys[-1]]); ti = np.array([tt[int(np.argmin(np.abs(tt - t)))] for t in ts])[:F]
    Ea = np.array([np.loadtxt(f"{A}/extrinsics/{f:03d}_0.txt") for f in range(F)]); Eb = np.array([np.loadtxt(f"{B}/extrinsics/{f:03d}_0.txt") for f in range(F)])
    Ra, Rb = Ea[:, :3, :3] @ R_ec.T, Eb[:, :3, :3] @ R_ec.T                                                       # ego -> world
    ch = lambda R: np.stack([Rot.from_matrix(R[f].T @ R[f + DT]).as_rotvec() for f in range(F - DT)])            # ego-frame rotation over DT frames
    tr, eg = ch(Rb), ch(Ra); ang = {}
    for nm in ("chassis", "cabin"):
        a = np.stack([np.interp(ti, *imu[nm][k]) for k in ("roll", "pitch", "yaw")], 1); Q = Rot.from_euler("ZYX", a[:, [2, 1, 0]]).as_matrix(); ang[nm] = ch(Q)
    p = lambda a, b: (float(a @ b / max(b @ b, 1e-12)), float(np.corrcoef(a, b)[0, 1])) if b.std() > 1e-6 else (np.nan, np.nan)
    row = []
    for ax, n in ((1, "pitch"), (0, "roll"), (2, "yaw")):
        y = tr[:, ax] - tr[:, ax].mean(); row.append(f"{n}: truth std {np.degrees(y.std()):.2f} deg | " + "  ".join(f"{m} {p(c[:, ax] - c[:, ax].mean(), y)[0]:+.2f}/{p(c[:, ax] - c[:, ax].mean(), y)[1]:+.2f}" for m, c in (("ego", eg), ("chassis", ang["chassis"]), ("cab", ang["cabin"]))))
        allrows.setdefault(n, []).append((eg[:, ax] - eg[:, ax].mean(), y))
    dz = lambda E: E[DT:, 2, 3] - E[:-DT, 2, 3]
    # height: compare in the LiDAR-refined world, whose global tilt is arbitrary -> remove a constant slope along the path (linear in horizontal distance)
    h = np.linalg.norm(np.diff(Eb[:, :2, 3], axis=0), axis=1); hd = np.concatenate([[0], np.cumsum(h)]); dh = hd[DT:] - hd[:-DT]; za, zb = dz(Ea), dz(Eb)
    for nm, z in (("dataset z", za), ("LiDAR z", zb)):
        c = np.polyfit(dh, z, 1) if dh.std() > 0.5 else [0, z.mean()]; row.append(f"{nm} change after removing a constant slope: std {100 * (z - np.polyval(c, dh)).std():.1f} cm")
    print(f"scene {s}: " + " || ".join(row), flush=True)
for n, r in allrows.items():
    a = np.concatenate([x[0] for x in r]); b = np.concatenate([x[1] for x in r]); print(f"ALL scenes {n}: ego_pose change vs LiDAR change slope {a @ b / (b @ b):+.2f} corr {np.corrcoef(a, b)[0, 1]:+.2f}; residual after the best scale {np.degrees(np.std(a - b * (a @ b) / (b @ b))):.3f} deg")
