"""Is the dataset's ego attitude consistent with the direction of travel? (CPU, no training, no image)
1) raw ego_pose over the window: height profile, slope of the path vs attitude pitch, heading of the path vs yaw
2) static-LiDAR map consistency (point-to-plane between sweeps f and f+k, as diag_lidar_align.py) as a function of ONE constant
   attitude offset in the ego frame (roll / pitch / yaw, about the midpoint of the front cameras), same for all frames
usage: python diag_pose_tilt.py [scene idx] [lo] [hi]"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
SC = int(sys.argv[1]) if len(sys.argv) > 1 else 4; LO = int(sys.argv[2]) if len(sys.argv) > 2 else 32; HI = int(sys.argv[3]) if len(sys.argv) > 3 else 112
H = os.path.expanduser("~"); D = f"{H}/gs/drivestudio/data/truckscenes/processed_10Hz/mini/{SC:03d}"; M = f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"
L = lambda n: json.load(open(f"{M}/{n}.json"))
se = {s["token"]: s["channel"] for s in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; pose = {p["token"]: p for p in L("ego_pose")}
scene = L("scene")[SC]; toks = {s["token"] for s in L("sample") if s["scene_token"] == scene["token"]}
c0 = sorted([x for x in L("sample_data") if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == "CAMERA_LEFT_FRONT"], key=lambda x: x["timestamp"])
R_ec0 = Rot.from_quat(np.array(cal[c0[0]["calibrated_sensor_token"]]["rotation"])[[1, 2, 3, 0]]).as_matrix()
t = np.array([x["timestamp"] for x in c0]) / 1e6; tr = np.array([pose[x["ego_pose_token"]]["translation"] for x in c0])
R = Rot.from_quat(np.array([pose[x["ego_pose_token"]]["rotation"] for x in c0])[:, [1, 2, 3, 0]]).as_matrix()
w = slice(LO, HI + 1); d = np.linalg.norm(np.gradient(tr[:, :2], t, axis=0), axis=1)
print(f"scene {SC} ({scene.get('description', '')[:60]}), frames {LO}..{HI}: speed {d[w].mean():.1f} m/s; ego_pose z: min {tr[w, 2].min():.3f} max {tr[w, 2].max():.3f}, distinct values {len(np.unique(tr[w, 2]))}")
v = tr[2:] - tr[:-2]; vb = np.einsum("nji,nj->ni", R[1:-1], v); sl = slice(LO - 1, HI)          # travel direction in the ego frame (x forward, y left, z up)
print(f"travel direction in the ego frame: pitch angle mean {np.degrees(np.arctan2(vb[sl, 2], vb[sl, 0])).mean():+.3f} deg (std {np.degrees(np.arctan2(vb[sl, 2], vb[sl, 0])).std():.3f}), "
      f"yaw angle mean {np.degrees(np.arctan2(vb[sl, 1], vb[sl, 0])).mean():+.3f} deg   (0 = the vehicle moves where its x axis points)")
fwd = R[w][:, :, 0]; print(f"ego x axis elevation mean {np.degrees(np.arcsin(fwd[:, 2])).mean():+.3f} deg; path elevation mean {np.degrees(np.arctan2(v[sl, 2], np.linalg.norm(v[sl, :2], axis=1))).mean():+.3f} deg")
info = json.load(open(f"{D}/instances/instances_info.json")); B = {}
for o in info.values():
    fa = o["frame_annotations"]
    for f, T, s in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"]): B.setdefault(f, []).append((np.array(T), np.array(s)))
E = lambda f, c: np.loadtxt(f"{D}/extrinsics/{f:03d}_{c}.txt")
ORG = E(LO, 0)[:3, 3].copy(); rng = np.random.RandomState(0); cache = {}


def sweep(f):
    if f not in cache:
        p = np.fromfile(f"{D}/lidar/{f:03d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        Lp = np.loadtxt(f"{D}/lidar_pose/{f:03d}.txt"); r = np.linalg.norm(p, axis=1); p = p[(r > 5) & (r < 50)]; pw = p @ Lp[:3, :3].T + Lp[:3, 3]; keep = np.ones(len(pw), bool)
        for T, s in B.get(f, []):
            q = (pw - T[:3, 3]) @ T[:3, :3]; keep &= ~np.all(np.abs(q) < s / 2 + np.array([1.5, 0.5, 0.5]), 1)
        E0, E1 = E(f, 0), E(f, 1); cache[f] = (pw[keep] - ORG, E0[:3, :3] @ R_ec0.T, 0.5 * (E0[:3, 3] + E1[:3, 3]) - ORG)
    return cache[f]


def cost(wv, dk, step=8):
    out = []
    for f in range(LO + 2, HI - dk, step):
        XY = []
        for g in (f, f + dk):
            p, Rwe, c = sweep(g); Rm = Rwe @ Rot.from_rotvec(np.radians(wv)).as_matrix() @ Rwe.T; XY.append((p - c) @ Rm.T + c)
        Q = XY[1][np.random.RandomState(f).choice(len(XY[1]), 2500, replace=False)]
        dd, i = cKDTree(XY[0]).query(Q, k=12); ok = dd[:, 0] < 0.5
        P = XY[0][i[ok]]; c = P.mean(1, keepdims=True); ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", P - c, P - c)); flat = (ev[:, 0] < 0.02 * ev[:, 1]) & (dd[ok, -1] < 1.5)
        out.append(np.median(np.abs(np.einsum("ni,ni->n", Q[ok] - c[:, 0], V[:, :, 0]))[flat]))
    return np.mean(out) * 100


base = [0.0, 0.0, 0.0]
for ax, nm, grid in ((1, "pitch", np.arange(-2.5, 2.6, 0.5)), (0, "roll", np.arange(-1, 1.1, 0.5)), (2, "yaw", np.arange(-1, 1.1, 0.5)), (1, "pitch fine", None)):
    if grid is None: grid = base[1] + np.arange(-0.3, 0.31, 0.1)
    cs = []
    for g in grid:
        x = list(base); x[ax] = g; cs.append(cost(x, 10))
    print(f"constant {nm:10s} offset (deg), gap 10 frames, point-to-plane cm: " + "  ".join(f"{g:+.1f}:{c:.1f}" for g, c in zip(grid, cs)), flush=True)
    base[ax] = float(grid[int(np.argmin(cs))])
print(f"best constant offset (roll, pitch, yaw) = {np.round(base, 2).tolist()} deg -> gap 2 / 5 / 10: {cost(base, 2):.2f} / {cost(base, 5):.2f} / {cost(base, 10):.2f} cm   (no offset: {cost([0, 0, 0], 2):.2f} / {cost([0, 0, 0], 5):.2f} / {cost([0, 0, 0], 10):.2f})")
