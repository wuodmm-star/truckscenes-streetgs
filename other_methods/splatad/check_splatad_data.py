"""Checks of the SplatAD TruckScenes dataparser OUTPUT (after SplatAD's own pose centring / conventions):
  1 lidar->camera projection with SplatAD's cameras+lidars == own projection from meta.json; overlay PNGs
  2 fraction of lidar points inside SplatAD's actor boxes (after its interpolation + actor_transform)
  3 lidar raster: points kept by SplatAD's own raster builder, elevations vs the lidar table range
  4 sensor velocities (used by SplatAD's lidar rolling-shutter adjustment) vs ego speed
usage (neurad venv): python check_splatad_data.py <export_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nerfstudio.cameras.lidars import LidarType
from nerfstudio.data.datamanagers.full_images_lidar_datamanager import FullImageLidarDatamanager, get_lidar_raster_params
from nerfstudio.data.dataparsers.truckscenes_dataparser import TruckScenesDataParserConfig
from nerfstudio.utils.poses import inverse as pose_inverse, to4x4

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
dp = TruckScenesDataParserConfig(data=D).setup()
o = dp.get_dataparser_outputs("train")
cams, lidars, pcs = o.cameras, o.metadata["lidars"], o.metadata["point_clouds"]
trajs = o.metadata["trajectories"]
meta = json.load(open(D / "meta.json"))
w2m = to4x4(o.dataparser_transform.double())  # world(origin-shifted) -> SplatAD frame
toff = o.time_offset
names = o.metadata["sensor_idx_to_name"]
print(f"train: {len(cams)} cams, {len(lidars)} lidar sweeps, {len(trajs)} trajectories, time_offset {toff:.3f}")
ok = True


def rep(name, cond, info):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {info}")


# ---- 1 projection
lid_idx = lidars.metadata["sensor_idxs"].squeeze(-1)
cam_idx = cams.metadata["sensor_idxs"].squeeze(-1)
errs = []
for k in (0, 30, 60):
    ci = k  # camera sample (sensor 0 = CAMERA_LEFT_FRONT)
    ct = float(cams.times[ci])
    # TOP_FRONT sweep closest in time
    tf = (lid_idx == lid_idx.min()).nonzero().squeeze(-1)
    li = int(tf[torch.argmin((lidars.times.squeeze(-1)[tf] - ct).abs())])
    pc = pcs[li][:, :3].double()
    l2w = to4x4(lidars.lidar_to_worlds[li].double())
    pw = pc @ l2w[:3, :3].T + l2w[:3, 3]
    c2w = to4x4(cams.camera_to_worlds[ci].double())
    pcam = (pw - c2w[:3, 3]) @ c2w[:3, :3]  # nerfstudio camera: x right, y up, z back
    front = pcam[:, 2] < -1.0
    fx, fy, cx, cy = [float(getattr(cams, a)[ci]) for a in ("fx", "fy", "cx", "cy")]
    u = fx * pcam[front, 0] / -pcam[front, 2] + cx
    v = fy * -pcam[front, 1] / -pcam[front, 2] + cy
    # own projection from meta (OpenCV), same camera sample and the same lidar sweep
    fname = Path(o.image_filenames[ci]).stem  # FFF_C
    f, c = int(fname[:3]), int(fname[4:])
    mc = [x for x in meta["cameras"] if x["frame"] == f and x["cam"] == c][0]
    pw0 = (pw - w2m[:3, 3]) @ w2m[:3, :3]  # back to the export world: w2m is world->centred, so inverse
    c2w0 = np.array(mc["c2w"])
    pc0 = (pw0[front].numpy() - c2w0[:3, 3]) @ c2w0[:3, :3]
    u0 = mc["fx"] * pc0[:, 0] / pc0[:, 2] + mc["cx"]
    v0 = mc["fy"] * pc0[:, 1] / pc0[:, 2] + mc["cy"]
    W, H = int(cams.width[ci]), int(cams.height[ci])
    ins = (u0 > 0) & (u0 < W) & (v0 > 0) & (v0 < H)
    errs.append(float(np.max(np.hypot(u.numpy() - u0, v.numpy() - v0)[ins])))
    img = np.array(Image.open(o.image_filenames[ci]).convert("RGB"))
    d = -pcam[front, 2].numpy()[ins]
    uu, vv = u.numpy()[ins].astype(int), v.numpy()[ins].astype(int)
    col = (255 * np.clip(d / 60.0, 0, 1)).astype(np.uint8)
    for du in (0, 1):
        for dv in (0, 1):
            m = (uu + du < W) & (vv + dv < H)
            img[vv[m] + dv, uu[m] + du] = np.stack([255 - col[m], col[m], np.full(m.sum(), 255)], -1)
    Image.fromarray(img).save(OUT / f"overlay_{fname}_lidar{names[int(lid_idx[li])]}.png")
rep("SplatAD lidar->camera projection == own projection", max(errs) < 0.1, f"max diff {max(errs):.4f} px (overlays in {OUT})")

# ---- 2 points inside actor boxes (at lidar times) for moving actors
inside, total = 0, 0
per_actor = []
for tr in trajs:
    ts = tr["timestamps"]
    for li in range(0, len(lidars), 7):
        t = lidars.times[li].item()
        j = int(torch.argmin((ts - t).abs()))
        if abs(ts[j] - t) > 0.06:
            continue
        box2w = to4x4(tr["poses"][j].double())
        l2w = to4x4(lidars.lidar_to_worlds[li].double())
        pw = pcs[li][:, :3].double() @ l2w[:3, :3].T + l2w[:3, 3]
        pb = (pw - box2w[:3, 3]) @ box2w[:3, :3]  # into SplatAD actor frame (x right, y forward, z up)
        wlh = tr["dims"].double()
        half = torch.stack([wlh[0], wlh[1], wlh[2]]) / 2  # SplatAD actor frame: x = width, y = length, z = height
        near = (pb.abs() < half + 1.0).all(-1)  # points within 1 m of the box
        inb = (pb.abs() <= half + 0.1).all(-1)
        if near.sum() > 20:
            per_actor.append(float(inb.sum() / near.sum()))
            inside += int(inb.sum())
            total += int(near.sum())
frac = inside / max(total, 1)
rep("lidar points near actors fall inside the boxes", frac > 0.6,
    f"inside/near(+1 m) = {frac:.3f} over {len(per_actor)} actor-sweeps, median per actor-sweep {np.median(per_actor):.3f}")

# ---- 3 raster
for lt in sorted({int(x) for x in lidars.lidar_type.flatten()}):
    sel = (lidars.lidar_type.flatten() == lt).nonzero().squeeze(-1)[:5]
    b, m, r = get_lidar_raster_params(LidarType(lt))
    kept, tot, el_out = 0, 0, 0
    for li in sel.tolist():
        lid = lidars[li:li + 1].to("cuda")
        pc = pcs[li].cuda()
        rp = FullImageLidarDatamanager._lidar_to_raster_pts(pc, lid, b.cuda(), m.cuda(), r, 1e3, is_eval=True)
        kept += int((rp[..., 2] > 0).sum())
        tot += len(pc)
        p = pc[:, :3]
        el = torch.rad2deg(torch.asin(p[:, 2] / p.norm(dim=-1)))
        el_out += int(((el < b.min().cuda()) | (el > b.max().cuda())).sum())
    rep(f"raster {LidarType(lt).name}", kept / tot > 0.9 and el_out / tot < 0.01,
        f"kept {kept / tot:.3f} of points (batched eval raster), elevation outside table {el_out / tot:.4f}")

# ---- 4 velocities
vl = lidars.metadata["linear_velocities_local"].norm(dim=-1)
vc = cams.metadata["linear_velocities_local"].norm(dim=-1)
ego = []
for i in range(1, len(meta["lidars"])):
    a, b_ = meta["lidars"][i - 1], meta["lidars"][i]
    if a["name"] == b_["name"] == "LIDAR_TOP_FRONT":
        ego.append(np.linalg.norm(np.array(b_["l2w"])[:3, 3] - np.array(a["l2w"])[:3, 3]) / (b_["time"] - a["time"]))
rep("sensor speeds ~ ego speed", abs(float(vl.median()) - np.median(ego)) < 2 and abs(float(vc.median()) - np.median(ego)) < 2,
    f"lidar median {vl.median():.2f} max {vl.max():.2f}, camera median {vc.median():.2f} max {vc.max():.2f}, "
    f"ego (TOP_FRONT poses) median {np.median(ego):.2f} m/s; point dt range "
    f"{min(float(p[:, 4].min()) for p in pcs):.3f}..{max(float(p[:, 4].max()) for p in pcs):.3f} s")
print("ALL PASS" if ok else "SOME CHECKS FAILED")
