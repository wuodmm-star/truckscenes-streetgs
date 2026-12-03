"""Test: are the roll / pitch of the TruckScenes ego_pose expressed in the wrong frame? (CPU, raw ego_pose + LiDAR-refined poses)
R_ds = dataset ego -> world rotation, psi = its heading.  Candidates for the true rotation (all keep the heading):
  ds          R_ds                                   (as stored)
  swap        Rz(psi) R_ds Rz(psi)^T                 stored = tilt (with BODY roll / pitch values) applied on the WORLD side: R_ds = T Rz(psi)
  swapT       Rz(psi) [R_ds Rz(psi)^T]^T             the same with the inverse tilt
  inv         Rz(psi) [Rz(psi)^T R_ds]^T             body tilt with both signs flipped
  flat        Rz(psi)                                no tilt at all
Truth: frame-to-frame (1 s) attitude CHANGES of the LiDAR-registered rig, gauge free. Second, independent test: mean angle between travel direction and
the candidate's x axis in the vertical plane (pitch mismatch, deg; a right attitude gives a small constant mounting / suspension angle in EVERY scene)."""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot
H = os.path.expanduser("~"); M = f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json")); DT = 10; R0 = f"{H}/gs/drivestudio/data/truckscenes"
se = {s["token"]: s["channel"] for s in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; scenes = L("scene"); sample = L("sample"); sd = L("sample_data"); pose = {p["token"]: p for p in L("ego_pose")}
Rz = lambda a: Rot.from_euler("z", a).as_matrix(); names = ["ds", "swap", "swapT", "inv", "flat"]; acc = {n: {"pitch": [], "roll": []} for n in names}; mism = {n: [] for n in names}
for s in (4, 3, 8, 6, 9, 2, 0):
    A, B = f"{R0}/processed_10Hz/mini/{s:03d}", f"{R0}/processed_10Hz_licpntF/mini/{s:03d}"; toks = {x["token"] for x in sample if x["scene_token"] == scenes[s]["token"]}
    x0 = sorted([x for x in sd if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == "CAMERA_LEFT_FRONT"], key=lambda x: x["timestamp"])
    R_ec = Rot.from_quat(np.array(cal[x0[0]["calibrated_sensor_token"]]["rotation"])[[1, 2, 3, 0]]).as_matrix(); F = len(os.listdir(f"{A}/lidar_pose"))
    Ea = np.array([np.loadtxt(f"{A}/extrinsics/{f:03d}_0.txt") for f in range(F)]); Eb = np.array([np.loadtxt(f"{B}/extrinsics/{f:03d}_0.txt") for f in range(F)])
    Rd, Rt = Ea[:, :3, :3] @ R_ec.T, Eb[:, :3, :3] @ R_ec.T; psi = np.arctan2(Rd[:, 1, 0], Rd[:, 0, 0])
    Z = np.array([Rz(a) for a in psi]); T = np.einsum("nij,nkj->nik", Rd, Z)                          # R_ds = T Z
    cand = {"ds": Rd, "swap": np.einsum("nij,njk->nik", Z, T), "swapT": np.einsum("nij,nkj->nik", Z, T), "inv": np.einsum("nij,nkj->nik", Z, np.einsum("nji,njk->nik", Z, Rd)), "flat": Z}
    cand["swapT"] = np.einsum("nij,njk->nik", Z, np.transpose(T, (0, 2, 1))); ch = lambda R: np.stack([Rot.from_matrix(R[f].T @ R[f + DT]).as_rotvec() for f in range(F - DT)])
    y = ch(Rt); v = Eb[2:, :3, 3] - Eb[:-2, :3, 3]; sp = np.linalg.norm(v, axis=1); ok = sp > 0.2
    line = []
    for n in names:
        c = ch(cand[n]); sl = {}
        for ax, k in ((1, "pitch"), (0, "roll")):
            a, b = c[:, ax] - c[:, ax].mean(), y[:, ax] - y[:, ax].mean(); acc[n][k].append((a, b)); sl[k] = (a @ b / (b @ b), np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 else np.nan)
        # travel direction (dataset path of the camera) in the candidate frame: needs the world path of the DATASET (its translations)
        vd = Ea[2:, :3, 3] - Ea[:-2, :3, 3]; vb = np.einsum("nji,nj->ni", cand[n][1:-1], vd); m = np.degrees(np.arctan2(vb[ok, 2], vb[ok, 0])); mism[n].append(m.mean())
        line.append(f"{n}: pitch {sl['pitch'][0]:+.2f}/{sl['pitch'][1]:+.2f} roll {sl['roll'][0]:+.2f}/{sl['roll'][1]:+.2f} travel-dir pitch {m.mean():+.2f}")
    print(f"scene {s} heading {np.degrees(np.unwrap(psi)).mean():+.0f} deg (range {np.degrees(np.ptp(np.unwrap(psi))):.0f}): " + " || ".join(line))
print("\nALL 7 scenes pooled: attitude changes vs LiDAR truth (slope / corr; 1 / 1 is perfect) and spread of the travel-direction pitch over the scenes")
for n in names:
    o = []
    for k in ("pitch", "roll"):
        a = np.concatenate([x[0] for x in acc[n][k]]); b = np.concatenate([x[1] for x in acc[n][k]]); o.append(f"{k} {a @ b / (b @ b):+.2f} / {np.corrcoef(a, b)[0, 1]:+.2f}" if a.std() > 1e-9 else f"{k} (no tilt)")
    print(f"  {n:6s} " + "   ".join(o) + f"   travel-direction pitch per scene: mean {np.mean(mism[n]):+.2f}, std {np.std(mism[n]):.2f} deg")
