"""No training. Structure of the learned camera corrections of a run (TRAIN images only):
 - common offset per camera vs per-frame part
 - do the two front cameras move together? (rotation vectors of both expressed in the cam-0 frame of the same frame)
 - how predictable is a frame from its neighbours: mean of +-1, and smoother fits over +-2, +-3 frames (leave-one-out)
usage: python diag_campose2.py <run dir>"""
import os, sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
run = sys.argv[1]; D = os.path.expanduser("~/gs/drivestudio/data/truckscenes/processed_10Hz/mini/004")
ck = torch.load(f"{run}/checkpoint_final.pth", map_location="cpu", weights_only=False)
W = ck["models"]["CamPose"]["embeds.weight"].numpy().astype(np.float64); n = W.shape[0]; ncam = 2; start = 32; fx = 640 / 3.0
a1 = W[:, 3:6] + np.array([1.0, 0, 0]); a2 = W[:, 6:9] + np.array([0, 1.0, 0])
b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True); b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1; b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
R = np.stack([b1, b2, np.cross(b1, b2)], 1)
rv = Rot.from_matrix(R).as_rotvec()                      # camera-frame rotation vector (rad): x right, y down, z forward
fr = np.arange(n) // ncam + start; cam = np.arange(n) % ncam; test = (fr % 8 == 0) & (fr > start)
px = lambda r: np.abs(r) * fx
print(os.path.basename(run))
for c in range(ncam):
    m = (cam == c) & ~test; v = rv[m]
    print(f"cam {c}: common offset (rotvec, px) {np.round(v.mean(0) * fx, 3)}   per-frame std (px) {np.round(v.std(0) * fx, 3)}   "
          f"|offset| {np.linalg.norm(v.mean(0)) * fx:.3f} px, rms per-frame part {np.sqrt(((v - v.mean(0)) ** 2).sum(1).mean()) * fx:.3f} px")
    print(f"        translation: mean {np.round(W[m, :3].mean(0) * 100, 3)} cm, std {np.round(W[m, :3].std(0) * 100, 3)} cm")
# both cameras in the cam-0 frame
F = [f for f in range(start, start + n // ncam) if not (f % 8 == 0 and f > start)]
v0 = np.array([rv[(f - start) * ncam + 0] for f in F]); v1c = []
for f in F:
    c0 = np.loadtxt(f"{D}/extrinsics/{f:03d}_0.txt")[:3, :3]; c1 = np.loadtxt(f"{D}/extrinsics/{f:03d}_1.txt")[:3, :3]
    v1c.append(c0.T @ c1 @ rv[(f - start) * ncam + 1])
v1c = np.array(v1c)
print("cam 0 vs cam 1 (both as rotation vectors in the cam-0 frame), per-frame part (offset removed):")
for a, nm in enumerate(("pitch-like (x)", "yaw-like (y)", "roll-like (z)")):
    x, y = v0[:, a] - v0[:, a].mean(), v1c[:, a] - v1c[:, a].mean()
    print(f"   {nm:15s} corr {np.corrcoef(x, y)[0, 1]:+.2f}   std cam0 {x.std() * fx:.3f} px, cam1 {y.std() * fx:.3f} px")
print(f"   common offsets in the cam-0 frame (px): cam0 {np.round(v0.mean(0) * fx, 3)}, cam1 {np.round(v1c.mean(0) * fx, 3)}")
# predictability (leave-one-out over train frames with all needed neighbours being train frames)
for c in range(ncam):
    V = {f: W[(f - start) * ncam + c] for f in F}; out = {}
    for name, offs, wts in (("mean of +-1", (-1, 1), (0.5, 0.5)), ("+-1 and +-2 (cubic)", (-2, -1, 1, 2), (-1 / 6, 4 / 6, 4 / 6, -1 / 6)),
                            ("+-1,2,3 (box mean)", (-3, -2, -1, 1, 2, 3), (1 / 6,) * 6), ("camera offset only", (), ())):
        res, own = [], []
        for f in F:
            if any(f + o not in V for o in (-3, -2, -1, 1, 2, 3)): continue
            pred = sum(w * V[f + o] for o, w in zip(offs, wts)) if offs else np.mean([V[g] for g in F if g != f], 0)
            res.append(np.linalg.norm((V[f] - pred)[3:])); own.append(np.linalg.norm(V[f][3:]))
        out[name] = (np.mean(res), np.mean(own), len(res))
    print(f"cam {c} leave-one-out rotation error (6d units; own magnitude {list(out.values())[0][1]:.5f}, n={list(out.values())[0][2]}): " + "; ".join(f"{k} {v[0]:.5f}" for k, v in out.items()))
