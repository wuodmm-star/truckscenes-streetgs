"""No training. How large are the learned per-image camera pose corrections (CamPose) of the base model, are they zero for
the test images, and are they smooth in time (= could a test frame borrow its neighbours' correction)?
usage: python diag_campose.py <run dir>"""
import os, sys
import numpy as np
import torch
run = sys.argv[1]
ck = torch.load(f"{run}/checkpoint_final.pth", map_location="cpu", weights_only=False)
W = ck["models"]["CamPose"]["embeds.weight"].numpy().astype(np.float64)       # (n_images, 9): dx (3) + d rot6d (6)
n = W.shape[0]; ncam = 2; nf = n // ncam; fx = 640 / 3.0
print(f"{os.path.basename(run)}: {n} images = {nf} frames x {ncam} cams")
a1 = W[:, 3:6] + np.array([1.0, 0, 0]); a2 = W[:, 6:9] + np.array([0, 1.0, 0])
b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True); b2 = a2 - (b1 * a2).sum(1, keepdims=True) * b1; b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
R = np.stack([b1, b2, np.cross(b1, b2)], 1)                                   # pytorch3d rotation_6d_to_matrix: rows b1, b2, b3
ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
tr = np.linalg.norm(W[:, :3], axis=1)
start = 32; fr = np.arange(n) // ncam + start; cam = np.arange(n) % ncam
test = np.isin(fr, np.arange(40, 113, 8))
for nm, m in (("TRAIN images", ~test), ("TEST images", test)):
    print(f"{nm:13s} n={m.sum():3d}: translation |dx| mean {tr[m].mean() * 100:.3f} cm, max {tr[m].max() * 100:.3f} cm; "
          f"rotation mean {ang[m].mean():.4f} deg, max {ang[m].max():.4f} deg  (= {np.radians(ang[m].mean()) * fx:.3f} / {np.radians(ang[m].max()) * fx:.3f} px at 660x314)")
# temporal smoothness per camera: correlation of the 9-vector between consecutive TRAIN frames, and how well the mean of
# the two neighbours predicts a train frame's own correction (leave-one-out, train frames whose two neighbours are train)
for c in range(ncam):
    V = {int(f): W[i] for i, f in enumerate(fr) if cam[i] == c and not test[i]}
    res, own = [], []
    for f in V:
        if f - 1 in V and f + 1 in V:
            res.append(np.linalg.norm(V[f] - 0.5 * (V[f - 1] + V[f + 1]))); own.append(np.linalg.norm(V[f]))
    print(f"cam {c}: leave-one-out, |own - mean(neighbours)| / |own| = {np.mean(res) / max(np.mean(own), 1e-12):.2f}  (0 = perfectly smooth, 1 = neighbours tell nothing; n={len(res)})")
