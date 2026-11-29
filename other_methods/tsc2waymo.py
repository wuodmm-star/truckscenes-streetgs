"""TruckScenes scene in drivestudio's "processed" layout -> the Street-Gaussians / BezierGS / SurfaceGS "Waymo" layout.

Fairness: images are written at the SAME resolution with the SAME pixels that drivestudio trains on (PIL bilinear
resize of the original JPG to int(943/3) x int(1980/3) = 314 x 660), intrinsics are scaled exactly like drivestudio
does, and the patched loaders do not resize again. All methods are then scored by one script on drivestudio's own
test images (frames 8, 16, ..., 192; cams 0 and 1).

Output layout (cam k = position in --cams):
  images/{t:06d}_{k}.png        RGB at load size            sky_mask/{t:03d}_{k}.png   0/255
  seg_npy/{t:06d}_{k}.npy       int32 connected components of the fine vehicle+human masks (object silhouettes)
  intrinsics/{k}.txt            fx fy cx cy 0 0 0 0 0 at load size
  extrinsics/{k}.txt            cam -> ego (OpenCV camera axes), taken at the first frame
  ego_pose/{t:06d}.txt          ego -> world;   ego_pose/{t:06d}_{k}.txt  chosen so that it @ extrinsic == our c2w
  pointcloud.npz                pointcloud {t: (N,3) ego frame}, camera_projection {t: (N,6) int16 [cam,u,v,-1,-1,-1]}
  track/track_info.txt          frame track class alpha h w l x y z heading speed   (box in the EGO frame)
  track/track_camera_vis.json   {track: {frame: [cams]}}
usage: python tsc2waymo.py <processed_scene_dir> <out_dir> [--cams 0,1] [--downscale 3]
"""
import argparse, json, math, os
import numpy as np
import cv2
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--cams", default="0,1"); ap.add_argument("--downscale", type=float, default=3.0)
a = ap.parse_args()
cams = [int(c) for c in a.cams.split(",")]
src, out = a.src, a.out
for d in ["images", "ego_pose", "extrinsics", "intrinsics", "sky_mask", "seg_npy", "track"]:
    os.makedirs(f"{out}/{d}", exist_ok=True)

frames = sorted({int(f[:3]) for f in os.listdir(f"{src}/images") if f.endswith(f"_{cams[0]}.jpg")})
W0, H0 = Image.open(f"{src}/images/{frames[0]:03d}_{cams[0]}.jpg").size
H, W = int(H0 / a.downscale), int(W0 / a.downscale)          # same rule as drivestudio pixel_source.load_size
print(f"{len(frames)} frames, cams {cams}, original {W0}x{H0} -> {W}x{H}")

T_ego = {t: np.loadtxt(f"{src}/lidar_pose/{t:03d}.txt") for t in frames}
C2W = {(t, c): np.loadtxt(f"{src}/extrinsics/{t:03d}_{c}.txt") for t in frames for c in cams}
K = {}
for k, c in enumerate(cams):
    fx, fy, cx, cy = np.loadtxt(f"{src}/intrinsics/{c}.txt")[:4]
    fx, cx = fx * W / W0, cx * W / W0
    fy, cy = fy * H / H0, cy * H / H0
    K[k] = (fx, fy, cx, cy)
    np.savetxt(f"{out}/intrinsics/{k}.txt", [fx, fy, cx, cy, 0, 0, 0, 0, 0])
cam2ego = {k: np.linalg.inv(T_ego[frames[0]]) @ C2W[(frames[0], c)] for k, c in enumerate(cams)}
for k in cam2ego:
    np.savetxt(f"{out}/extrinsics/{k}.txt", cam2ego[k])
for t in frames:
    np.savetxt(f"{out}/ego_pose/{t:06d}.txt", T_ego[t])
    for k, c in enumerate(cams):
        np.savetxt(f"{out}/ego_pose/{t:06d}_{k}.txt", C2W[(t, c)] @ np.linalg.inv(cam2ego[k]))


def project(Pw, t, k):
    """world points -> (u, v, z) in camera k at frame t (load-size pixels)"""
    w2c = np.linalg.inv(C2W[(t, cams[k])])
    pc = Pw @ w2c[:3, :3].T + w2c[:3, 3]
    fx, fy, cx, cy = K[k]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * pc[:, 0] / z + cx; v = fy * pc[:, 1] / z + cy
    return u, v, z


# images, sky masks, silhouettes
for t in frames:
    for k, c in enumerate(cams):
        Image.open(f"{src}/images/{t:03d}_{c}.jpg").convert("RGB").resize((W, H), Image.BILINEAR).save(f"{out}/images/{t:06d}_{k}.png")
        sky = np.array(Image.open(f"{src}/sky_masks/{t:03d}_{c}.png").convert("L").resize((W, H), Image.BILINEAR)) > 127
        sk = Image.fromarray((sky * 255).astype(np.uint8))
        sk.save(f"{out}/sky_mask/{t:03d}_{k}.png")   # BezierGS name
        sk.save(f"{out}/sky_mask/{t:06d}_{k}.png")   # SurfaceGS name
        dyn = np.zeros((H, W), bool)
        for g in ("vehicle", "human"):
            f = f"{src}/fine_dynamic_masks/{g}/{t:03d}_{c}.png"
            if os.path.exists(f):
                dyn |= np.array(Image.open(f).convert("L").resize((W, H), Image.BILINEAR)) > 127
        _, lab = cv2.connectedComponents(dyn.astype(np.uint8), connectivity=8)
        np.save(f"{out}/seg_npy/{t:06d}_{k}.npy", lab.astype(np.int32))
print("images / sky / seg written")

# LiDAR (ego frame) + first-camera projection
pcs, prj = {}, {}
for t in frames:
    p = np.fromfile(f"{src}/lidar/{t:03d}.bin", np.float32).reshape(-1, 4)[:, :3]
    Pw = p.astype(np.float64) @ T_ego[t][:3, :3].T + T_ego[t][:3, 3]
    pr = np.full((len(p), 6), -1, np.int16)
    free = np.ones(len(p), bool)
    for k in range(len(cams)):
        u, v, z = project(Pw, t, k)
        ok = free & (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pr[ok, 0] = k; pr[ok, 1] = np.floor(u[ok]).astype(np.int16); pr[ok, 2] = np.floor(v[ok]).astype(np.int16)
        free &= ~ok
    pcs[t] = p.astype(np.float32); prj[t] = pr
np.savez_compressed(f"{out}/pointcloud.npz", pointcloud=pcs, camera_projection=prj)
print("pointcloud.npz written")

# tracks (box in the ego frame of each frame) and camera visibility
info = json.load(open(f"{src}/instances/instances_info.json"))
def cls_map(c):
    if c.startswith("human."): return "pedestrian"
    if c in ("vehicle.bicycle", "vehicle.motorcycle"): return "cyclist"
    if c.startswith("vehicle.") and c != "vehicle.ego_trailer": return "vehicle"
    return "misc"
lines = ["frame_id track_id object_class alpha box_height box_width box_length box_center_x box_center_y box_center_z box_heading speed"]
vis = {}
for tid, o in info.items():
    fa = o["frame_annotations"]; cl = cls_map(o["class_name"])
    M = {f: np.array(m) for f, m in zip(fa["frame_idx"], fa["obj_to_world"])}
    S = {f: np.array(s) for f, s in zip(fa["frame_idx"], fa["box_size"])}
    vis[str(tid)] = {}
    for f in fa["frame_idx"]:
        if f not in T_ego: continue
        oe = np.linalg.inv(T_ego[f]) @ M[f]
        heading = math.atan2(oe[1, 0], oe[0, 0])
        f0, f1 = (f - 1 if f - 1 in M else f), (f + 1 if f + 1 in M else f)
        speed = 0.0 if f1 == f0 else float(np.linalg.norm(M[f1][:2, 3] - M[f0][:2, 3]) * 10.0 / (f1 - f0))
        l, w, h = S[f]
        lines.append(f"{f} {tid} {cl} -10 {h} {w} {l} {oe[0, 3]} {oe[1, 3]} {oe[2, 3]} {heading} {speed}")
        corners = np.array([[sx * l / 2, sy * w / 2, sz * h / 2] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])
        Pw = corners @ M[f][:3, :3].T + M[f][:3, 3]
        vk = []
        for k in range(len(cams)):
            u, v, z = project(Pw, f, k)
            if np.any((z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)): vk.append(k)
        vis[str(tid)][str(f)] = vk
open(f"{out}/track/track_info.txt", "w").write("\n".join(lines) + "\n")
json.dump(vis, open(f"{out}/track/track_camera_vis.json", "w"))
print(f"tracks: {len(info)} objects, {len(lines) - 1} boxes -> {out}")
