"""LiDAR pose refinement for a processed TruckScenes scene (CPU, LiDAR + dataset poses only, no image).
 1. constant attitude: pitch offset that makes the static LiDAR map most consistent (coarse-to-fine scan), about the front-camera midpoint
 2. per frame: point-to-plane scan-to-map registration (static points; map = previous MAPN refined sweeps, voxel-thinned, normals from 12
    neighbours), Gauss-Newton with Huber weights and a prior on the correction (relative to the previous frame's correction):
    the dataset's horizontal position is trusted more than its attitude / height
 3. the whole rig moves with it: T'(f) = P(f) T(f) for cameras and LiDAR; boxes: annotated on keyframe LiDAR (every 5th frame) ->
    box'(k) = P(k) box(k), re-interpolated to the frames in between (linear / slerp)
Test frames: their LiDAR sweep is used to localise the rig (as any dataset's given test poses are); their images are never read.
--no_test_lidar: test frames (multiples of 8) are NOT registered, their P is interpolated from the neighbours, and they never enter the map.
usage: python lidar_posefix.py <scene> <out root name> [--lo 0 --hi N] [--no_test_lidar]"""
import argparse, json, os, shutil
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp
ap = argparse.ArgumentParser(); ap.add_argument("scene", type=int); ap.add_argument("name"); ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=-1)
ap.add_argument("--no_test_lidar", action="store_true"); ap.add_argument("--dataset", default="truckscenes", choices=["truckscenes", "nuscenes"]); a = ap.parse_args()
NU = a.dataset == "nuscenes"; ACC = 2 if NU else 0        # single 32-beam LiDAR: local planes from 2 * ACC + 1 accumulated sweeps, line-like neighbourhoods rejected
MAPN, VOX = 10, 0.25; SIG_T = np.array([0.02, 0.02, 0.05]); SIG_R = np.radians(0.15)      # per-frame change of the correction: x, y, z (m), angles
H = os.path.expanduser("~"); R0 = f"{H}/gs/drivestudio/data/{a.dataset}"; SRC, DST = f"{R0}/processed_10Hz/mini/{a.scene:03d}", f"{R0}/{a.name}/mini/{a.scene:03d}"
assert not os.path.exists(DST), f"{DST} exists"
M = f"{H}/gs/data/nuscenes/raw/v1.0-mini" if NU else f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json"))
se = {s["token"]: s["channel"] for s in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; tok = L("scene")[a.scene]["token"]
toks = {s["token"] for s in L("sample") if s["scene_token"] == tok}
x0 = next(x for x in L("sample_data") if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == ("CAM_FRONT" if NU else "CAMERA_LEFT_FRONT"))
R_ec0 = Rot.from_quat(np.array(cal[x0["calibrated_sensor_token"]]["rotation"])[[1, 2, 3, 0]]).as_matrix()
F = len(os.listdir(f"{SRC}/lidar_pose")); HI = F - 1 if a.hi < 0 else a.hi; LO = a.lo
E = {(f, c): np.loadtxt(f"{SRC}/extrinsics/{f:03d}_{c}.txt") for f in range(F) for c in range(len(os.listdir(f"{SRC}/intrinsics")))}; LP = {f: np.loadtxt(f"{SRC}/lidar_pose/{f:03d}.txt") for f in range(F)}
ORG = E[(LO, 0)][:3, 3].copy()
info = json.load(open(f"{SRC}/instances/instances_info.json")); B = {}
for o in info.values():
    fa = o["frame_annotations"]
    for f, T, s in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"]): B.setdefault(f, []).append((np.array(T), np.array(s)))
tst = lambda f: f % 8 == 0 and f > LO


def static(f, rmax=60):
    p = np.fromfile(f"{SRC}/lidar/{f:03d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64); r = np.linalg.norm(p, axis=1); p = p[(r > 4) & (r < rmax)]
    pw = p @ LP[f][:3, :3].T + LP[f][:3, 3]; keep = np.ones(len(pw), bool)
    for T, s in B.get(f, []):
        q = (pw - T[:3, 3]) @ T[:3, :3]; keep &= ~np.all(np.abs(q) < s / 2 + np.array([1.5, 0.5, 0.5]), 1)
    return pw[keep] - ORG


def thin(p, v):
    _, i = np.unique(np.floor(p / v).astype(np.int64), axis=0, return_index=True); return p[i]


S = {f: thin(static(f), 0.10) for f in range(LO, HI + 1)}
PIV = {f: 0.5 * (E[(f, 0)][:3, 3] + E[(f, 1)][:3, 3]) - ORG for f in range(LO, HI + 1)}; RWE = {f: E[(f, 0)][:3, :3] @ R_ec0.T for f in range(LO, HI + 1)}


def Pc(f, w):                                       # constant ego-frame attitude offset about the camera midpoint (coordinates minus ORG)
    T = np.eye(4); T[:3, :3] = RWE[f] @ Rot.from_rotvec(w).as_matrix() @ RWE[f].T; T[:3, 3] = PIV[f] - T[:3, :3] @ PIV[f]; return T


ap_ = lambda T, p: p @ T[:3, :3].T + T[:3, 3]


def planes(tree, A, Q, dmax):
    d, i = tree.query(Q, k=12, workers=4); ok = d[:, 0] < dmax; P = A[i[ok]]; c = P.mean(1); X = P - c[:, None]
    ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X)); g = (ev[:, 0] < 0.03 * ev[:, 1]) & (d[ok, -1] < 1.5) & (ev[:, 1] > (0.05 if NU else 0.0) * ev[:, 2]); ii = np.nonzero(ok)[0][g]
    return ii, c[g], V[g][:, :, 0]


def consistency(P, gaps=(2, 5, 10), step=6, n=2500):
    out = []
    for dk in gaps:
        v = []
        for f in range(LO + 2, HI - dk, step):
            A = ap_(P[f], S[f]) if not ACC else np.concatenate([ap_(P[g], S[g]) for g in range(max(LO, f - 2 * ACC), f + 1) if g in P]); Q = ap_(P[f + dk], S[f + dk]); Q = Q[np.random.RandomState(f).choice(len(Q), min(n, len(Q)), replace=False)]
            ii, c, nn = planes(cKDTree(A), A, Q, 0.5)
            if len(ii) > 50: v.append(np.median(np.abs(((Q[ii] - c) * nn).sum(1))))
        out.append(100 * np.mean(v))
    return out


I0 = {f: np.eye(4) for f in range(LO, HI + 1)}
print(f"scene {a.scene}: frames {LO}..{HI}; static map consistency gap 2 / 5 / 10 frames (cm)\n  dataset poses        : " + " / ".join(f"{x:.2f}" for x in consistency(I0)), flush=True)
best = 0.0
for gap, half, st in ((2, 4.0, 0.5), (5, 0.5, 0.25), (10, 0.3, 0.1)):      # short gap first: a long gap has false minima (misalignment > matching radius)
    grid = best + np.arange(-half, half + 1e-6, st)
    cs = [consistency({f: Pc(f, np.radians([0, g, 0])) for f in I0}, gaps=(gap,), step=8, n=2000)[0] for g in grid]; best = float(grid[int(np.nanargmin(cs))])
    print(f"    pitch scan gap {gap}: " + " ".join(f"{g:+.2f}:{c:.1f}" for g, c in zip(grid, cs)), flush=True)
Pconst = {f: Pc(f, np.radians([0, best, 0])) for f in I0}
print(f"  constant pitch {best:+.2f}° : " + " / ".join(f"{x:.2f}" for x in consistency(Pconst)), flush=True)
P = {}; prev = np.zeros(6)                          # correction on top of Pconst: rotvec (world axes) about the pivot, translation
def Dc(f, x):
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); c = PIV[f]; T[:3, 3] = c - T[:3, :3] @ c + x[3:]; return T @ Pconst[f]
X = {}; hist = []; info6 = np.r_[np.full(3, 1 / SIG_R ** 2), 1 / SIG_T ** 2]
for f in range(LO, HI + 1):
    if a.no_test_lidar and tst(f): continue
    if not hist: x = np.zeros(6)
    else:
        A = thin(np.concatenate([ap_(P[g], S[g]) for g in hist[-MAPN:]]), VOX); tree = cKDTree(A); x = prev.copy()
        Q0 = S[f][np.random.RandomState(f).choice(len(S[f]), min(12000, len(S[f])), replace=False)]
        for it in range(12):
            Q = ap_(Dc(f, x), Q0); ii, c, n = planes(tree, A, Q, 1.0 if it < 3 else 0.4); q = Q[ii]; r = ((q - c) * n).sum(1); k = 0.05 if it >= 3 else 0.15
            w = np.minimum(1, k / np.maximum(np.abs(r), 1e-9)) / 0.05 ** 2 * min(1.0, 400 / max(len(r), 1))      # ~400 independent plane hits
            J = np.c_[np.cross(q - PIV[f], n), n]; Hm = (J * w[:, None]).T @ J + np.diag(info6); g_ = (J * w[:, None]).T @ r + info6 * (x - prev)
            dx = -np.linalg.solve(Hm, g_); x = x + dx
            if np.abs(dx).max() < 1e-5: break
    X[f] = x; P[f] = Dc(f, x); prev = x; hist.append(f)
if a.no_test_lidar:
    for f in range(LO, HI + 1):
        if f not in X: g = [h for h in (f - 1, f + 1) if h in X]; X[f] = np.mean([X[h] for h in g], 0); P[f] = Dc(f, X[f])
print("  per-frame LiDAR fit  : " + " / ".join(f"{x:.2f}" for x in consistency(P)))
XX = np.array([X[f] for f in range(LO, HI + 1)]); print(f"  correction on top of the constant: rot rms {np.degrees(np.sqrt((XX[:, :3] ** 2).mean(0))).round(3).tolist()} deg (world axes), translation rms {(100 * np.sqrt((XX[:, 3:] ** 2).mean(0))).round(1).tolist()} cm, "
      f"frame-to-frame rot std {np.degrees(np.diff(XX[:, :3], axis=0).std(0)).round(3).tolist()} deg")
# ---- write
Tr = np.eye(4); Tr[:3, 3] = ORG; Ti = np.eye(4); Ti[:3, 3] = -ORG; PW = {f: Tr @ P[min(max(f, LO), HI)] @ Ti for f in range(F)}
os.makedirs(DST)
for d in os.listdir(SRC):
    if d not in ("extrinsics", "lidar_pose", "instances", "check"): os.symlink(f"{SRC}/{d}", f"{DST}/{d}")
for d in ("extrinsics", "lidar_pose", "instances"): os.makedirs(f"{DST}/{d}")
for (f, c), T in E.items(): np.savetxt(f"{DST}/extrinsics/{f:03d}_{c}.txt", PW[f] @ T)
for f, T in LP.items(): np.savetxt(f"{DST}/lidar_pose/{f:03d}.txt", PW[f] @ T)
for o in info.values():
    fa = o["frame_annotations"]; fr = fa["frame_idx"]; T0 = dict(zip(fr, (np.array(T) for T in fa["obj_to_world"]))); ks = [f for f in fr if f % 5 == 0]; new = []
    if a.no_test_lidar: pass                         # keyframe P of a test frame is already the neighbours' mean
    for f in fr:
        k0, k1 = [k for k in ks if k <= f], [k for k in ks if k >= f]
        if not k0 or not k1 or k0[-1] == k1[0]: new.append((PW[f if not ks or f in ks else (k0[-1] if k0 else k1[0])] @ T0[f]).tolist()); continue
        A0, A1 = PW[k0[-1]] @ T0[k0[-1]], PW[k1[0]] @ T0[k1[0]]; u = (f - k0[-1]) / (k1[0] - k0[-1]); T = np.eye(4)
        T[:3, :3] = Slerp([0, 1], Rot.from_matrix(np.stack([A0[:3, :3], A1[:3, :3]])))(u).as_matrix(); T[:3, 3] = (1 - u) * A0[:3, 3] + u * A1[:3, 3]; new.append(T.tolist())
    fa["obj_to_world"] = new
json.dump(info, open(f"{DST}/instances/instances_info.json", "w")); shutil.copy(f"{SRC}/instances/frame_instances.json", f"{DST}/instances/frame_instances.json")
json.dump(dict(const_pitch_deg=best, lo=LO, hi=HI, no_test_lidar=a.no_test_lidar, x={f: X[f].tolist() for f in X}), open(f"{DST}/posefix.json", "w")); print("  wrote", DST)
