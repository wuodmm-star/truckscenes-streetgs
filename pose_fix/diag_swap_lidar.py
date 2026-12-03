"""Closed-form test of the cause (CPU, no training, no image, no LiDAR registration): how much does each step fix the static LiDAR map?
  ds       dataset pose                      swap     tilt moved from the world axes to the body axes (Rz(psi) R_ds Rz(psi)^T)
  swap+cab swap, then the rig (cameras + LiDARs on the cab) additionally rotated by cab IMU minus chassis IMU (roll, pitch; 100 Hz, mean of the scene removed),
           about the midpoint of the front cameras (the position of the pivot hardly matters here)
Metric: point-to-plane median between static sweeps 0.2 / 0.5 / 1.0 s apart (cm), as lidar_posefix.py; LiDAR-registered poses = licpntF for reference.
usage: python diag_swap_lidar.py"""
import json, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
H = os.path.expanduser("~"); M = f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json")); R0 = f"{H}/gs/drivestudio/data/truckscenes"
se = {s["token"]: s["channel"] for s in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; scenes = L("scene"); sample = L("sample"); sd = L("sample_data"); pose = {p["token"]: p for p in L("ego_pose")}
imu = {}
for nm in ("cabin", "chassis"):
    r = L(f"ego_motion_{nm}"); t = np.array([x["timestamp"] for x in r]); o = np.argsort(t); imu[nm] = {k: (t[o], np.unwrap(np.array([x[k] for x in r])[o])) for k in ("roll", "pitch")}
Rz = lambda a: Rot.from_euler("z", a).as_matrix(); GAPS = (2, 5, 10); tot = {}
def planes(A, Q, dmax):
    d, i = cKDTree(A).query(Q, k=12, workers=3); ok = d[:, 0] < dmax; P = A[i[ok]]; c = P.mean(1); X = P - c[:, None]
    ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X)); g = (ev[:, 0] < 0.03 * ev[:, 1]) & (d[ok, -1] < 1.5); return np.nonzero(ok)[0][g], c[g], V[g][:, :, 0]
for s in (4, 3, 8, 6, 9, 2, 0):
    A, B = f"{R0}/processed_10Hz/mini/{s:03d}", f"{R0}/processed_10Hz_licpntF/mini/{s:03d}"; toks = {x["token"] for x in sample if x["scene_token"] == scenes[s]["token"]}
    x0 = sorted([x for x in sd if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == "CAMERA_LEFT_FRONT"], key=lambda x: x["timestamp"]); c0 = cal[x0[0]["calibrated_sensor_token"]]
    R_ec = Rot.from_quat(np.array(c0["rotation"])[[1, 2, 3, 0]]).as_matrix(); t_ec = np.array(c0["translation"]); F = len(os.listdir(f"{A}/lidar_pose")); tv = np.array([x["timestamp"] for x in x0])
    keys = np.array(sorted(x["timestamp"] for x in sample if x["token"] in toks)); N = 4
    ts = np.array([int(keys[i] + j * (keys[i + 1] - keys[i]) / (N + 1)) for i in range(len(keys) - 1) for j in range(N + 1)] + [keys[-1]])[:F]
    tim = np.array([tv[int(np.argmin(np.abs(tv - t)))] for t in ts])
    Ea = np.array([np.loadtxt(f"{A}/extrinsics/{f:03d}_0.txt") for f in range(F)]); Eb = np.array([np.loadtxt(f"{B}/extrinsics/{f:03d}_0.txt") for f in range(F)]); Lp = np.array([np.loadtxt(f"{A}/lidar_pose/{f:03d}.txt") for f in range(F)])
    Rd = Ea[:, :3, :3] @ R_ec.T; org = Ea[0, :3, 3].copy(); te = Ea[:, :3, 3] - np.einsum("nij,j->ni", Rd, t_ec)                           # ego origin (dataset)
    psi = np.arctan2(Rd[:, 1, 0], Rd[:, 0, 0]); Z = np.array([Rz(a) for a in psi]); Rsw = np.einsum("nij,njk,nlk->nil", Z, np.einsum("nij,nkj->nik", Rd, Z), np.repeat(np.eye(3)[None], F, 0))
    Rsw = np.einsum("nij,njk->nik", Z, np.einsum("nij,nkj->nik", Rd, Z)); d = np.zeros((F, 3))
    for j, k in ((0, "roll"), (1, "pitch")):
        x = np.interp(tim, *imu["cabin"][k]) - np.interp(tim, *imu["chassis"][k]); d[:, j] = x - x.mean()
    Rcab = Rot.from_rotvec(d).as_matrix(); piv = 0.5 * (np.array(cal[x0[0]["calibrated_sensor_token"]]["translation"]) + t_ec)
    T = lambda R, t: np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
    P = {"ds": [np.eye(4)] * F, "licp": []}; Sw, Sc = [], []
    for f in range(F):
        Td = T(Rd[f], te[f]); Ts = T(Rsw[f], te[f]); Sw.append(Ts @ np.linalg.inv(Td)); Tc = np.eye(4); Tc[:3, :3] = Rcab[f]; Tc[:3, 3] = piv - Rcab[f] @ piv; Sc.append(Ts @ Tc @ np.linalg.inv(Td))
        P["licp"].append(Eb[f] @ np.linalg.inv(Ea[f]))
    P["swap"], P["swap+cab"] = Sw, Sc
    info = json.load(open(f"{A}/instances/instances_info.json")); bx = {}
    for o in info.values():
        fa = o["frame_annotations"]
        for f, To, sz in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"]): bx.setdefault(f, []).append((np.array(To), np.array(sz)))
    cache = {}
    def sweep(f):
        if f not in cache:
            p = np.fromfile(f"{A}/lidar/{f:03d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64); r = np.linalg.norm(p, axis=1); p = p[(r > 4) & (r < 60)]; pw = p @ Lp[f][:3, :3].T + Lp[f][:3, 3]; k = np.ones(len(pw), bool)
            for To, sz in bx.get(f, []):
                q = (pw - To[:3, 3]) @ To[:3, :3]; k &= ~np.all(np.abs(q) < sz / 2 + np.array([1.5, 0.5, 0.5]), 1)
            p = pw[k]; _, i = np.unique(np.floor(p / 0.1).astype(np.int64), axis=0, return_index=True); cache[f] = p[i]
        return cache[f]
    res = {n: [] for n in P}
    for dk in GAPS:
        fs = range(2, F - dk, 10); v = {n: [] for n in P}
        for f in fs:
            for n in P:
                ap = lambda g: sweep(g) @ P[n][g][:3, :3].T + P[n][g][:3, 3]; X = ap(f); Q = ap(f + dk); Q = Q[np.random.RandomState(f).choice(len(Q), min(1500, len(Q)), replace=False)]; ii, c, nn = planes(X, Q, 0.5)
                if len(ii) > 50: v[n].append(np.median(np.abs(((Q[ii] - c) * nn).sum(1))))
        for n in P: res[n].append(100 * np.mean(v[n]))
    print(f"scene {s}: " + "  ".join(f"{n} " + "/".join(f"{x:.1f}" for x in res[n]) for n in ("ds", "swap", "swap+cab", "licp")), flush=True)
    for n in P: tot.setdefault(n, []).append(res[n])
print("MEAN over the 7 scenes (cm, gap 0.2 / 0.5 / 1.0 s): " + "   ".join(f"{n} " + " / ".join(f"{x:.1f}" for x in np.mean(tot[n], 0)) for n in ("ds", "swap", "swap+cab", "licp")))
