"""No training. drivestudio learns a camera pose correction (CamPose embedding) for every TRAIN image and leaves the TEST
images at zero, while a test frame's VEHICLE poses are already taken as the mean of its two neighbouring train frames.
This copies a finished run and gives every test image a camera correction built ONLY from train-frame corrections:
  interp : mean of the corrections of the previous and the next frame of the same camera (both are train frames)
  mean   : mean correction of all train images of the same camera (the common offset only)
No test image is read. Writes <O>/<src>_<mode>/checkpoint_final.pth + config.yaml -> score with the usual tools.
usage: python sg_campose_interp.py <src run dir> <interp|mean>"""
import os, sys
import numpy as np
import torch
from omegaconf import OmegaConf
src, mode = sys.argv[1].rstrip("/"), sys.argv[2]
dst = f"{src}_cam{mode}"
assert not os.path.exists(dst), f"{dst} exists"
cfg = OmegaConf.load(f"{src}/config.yaml")
ncam = len(cfg.data.pixel_source.cameras); start, end = int(cfg.data.start_timestep), int(cfg.data.end_timestep)
stride = int(cfg.data.pixel_source.test_image_stride)
ck = torch.load(f"{src}/checkpoint_final.pth", map_location="cuda", weights_only=False)
W = ck["models"]["CamPose"]["embeds.weight"]
n = W.shape[0]; assert n == (end - start + 1) * ncam, (n, start, end, ncam)
fr = torch.arange(n, device=W.device) // ncam + start; cam = torch.arange(n, device=W.device) % ncam
test = (fr % stride == 0) & (fr > start)          # the window's first frame (32) is a train frame; test = 40, 48, ..., 112
assert float(W[test].abs().max()) == 0.0, "test corrections are not zero in the source run"
assert float(W[~test].abs().max()) > 0.0
new = W.clone(); used = set()
for i in torch.nonzero(test).flatten().tolist():
    f, c = int(fr[i]), int(cam[i])
    if mode in ("interp", "rig"):
        nb = [j for j in (i - ncam, i + ncam) if 0 <= j < n and not bool(test[j])]
        assert nb and all(int(cam[j]) == c and abs(int(fr[j]) - f) == 1 for j in nb)
    else:
        nb = [j for j in range(n) if int(cam[j]) == c and not bool(test[j])]
    new[i] = W[nb].mean(0); used |= {int(fr[j]) for j in nb}
assert not (used & {int(x) for x in fr[test].tolist()}), "a test frame was used"
if mode == "rig":
    # The two cameras sit on the same cab: their per-frame corrections move together (corr 0.96 pitch, 0.86 roll in the base
    # run). Per test image: rotation = own camera's common offset + mean over BOTH cameras and both neighbour frames of the
    # per-frame part (offset removed), each brought into this camera's frame with the calibrated camera-to-camera rotation.
    from scipy.spatial.transform import Rotation as Rot
    D = os.path.join(os.path.expanduser("~/gs/drivestudio"), cfg.data.data_root, f"{int(cfg.data.scene_idx):03d}")
    Wn = W.detach().cpu().numpy().astype(np.float64)

    def to_rv(e):
        a1 = e[3:6] + np.array([1.0, 0, 0]); a2 = e[6:9] + np.array([0, 1.0, 0])
        b1 = a1 / np.linalg.norm(a1); b2 = a2 - (b1 @ a2) * b1; b2 /= np.linalg.norm(b2)
        return Rot.from_matrix(np.stack([b1, b2, np.cross(b1, b2)])).as_rotvec()
    rv = np.array([to_rv(e) for e in Wn]); tm = (~test).cpu().numpy(); cm = cam.cpu().numpy(); fm = fr.cpu().numpy()
    off = {c: rv[tm & (cm == c)].mean(0) for c in range(ncam)}
    Rc = lambda f, c: np.loadtxt(f"{D}/extrinsics/{f:03d}_{c}.txt")[:3, :3]
    for i in torch.nonzero(test).flatten().tolist():
        f, c = int(fm[i]), int(cm[i]); parts = []
        for g in (f - 1, f + 1):
            if not (start <= g <= end) or (g % stride == 0 and g > start): continue
            for k in range(ncam):
                j = (g - start) * ncam + k
                parts.append(Rc(g, c).T @ Rc(g, k) @ (rv[j] - off[k])); used.add(g)
        Rm = Rot.from_rotvec(off[c] + np.mean(parts, 0)).as_matrix()
        e = Wn[[j for j in (i - ncam, i + ncam) if 0 <= j < n and tm[j]]].mean(0)          # translation part: own camera's neighbours
        e[3:9] = Rm[:2].reshape(-1) - np.array([1.0, 0, 0, 0, 1.0, 0])
        new[i] = torch.tensor(e, dtype=W.dtype, device=W.device)
    assert not (used & {int(x) for x in fr[test].tolist()}), "a test frame was used"
ck["models"]["CamPose"]["embeds.weight"] = new
os.makedirs(dst)
torch.save(ck, f"{dst}/checkpoint_final.pth")
cfg.log_dir = dst; OmegaConf.save(cfg, f"{dst}/config.yaml")
d = (new[test] - W[test]).norm(dim=1)
print(f"{os.path.basename(dst)}: {int(test.sum())} test images got a correction from train frames {sorted(used)[:4]}..{sorted(used)[-2:]} "
      f"({len(used)} frames); |correction| mean {float(d.mean()):.5f}; nothing else changed")
