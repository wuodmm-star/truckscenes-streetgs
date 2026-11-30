"""Export TruckScenes scene <S>, timeline frames F0..F1 for SplatAD (neurad-studio), consistent with the drivestudio v1 data:
  * cameras = the SAME processed image files drivestudio uses (copies of the raw jpgs), resized exactly like drivestudio
    (PIL BILINEAR to (int(W/3), int(H/3)) = 660x314) and saved as lossless PNG -> identical GT pixels; intrinsics scaled
    like drivestudio (fx*W'/W, fy*H'/H, cx*W'/W, cy*H'/H); c2w recomputed from metadata and checked against the
    processed extrinsics
  * camera time = the real image timestamp (SplatAD-native; drivestudio v1 used the uniform timeline time)
  * lidars = the 6 raw sweeps the v1 preprocess picked for each timeline frame (closest in time), kept PER SENSOR in the
    sensor frame (x, y, z, intensity, per-point time offset in s); own tractor+trailer and >120 m removed like v1
  * boxes = raw 2 Hz keyframe annotations of the v1 dynamic classes, with their real timestamps
  * world origin shifted by a fixed float64 offset (UTM-sized coordinates would lose precision in float32)
usage: python -I export_splatad.py <raw_root> <drivestudio_processed_scene_dir> <out_dir> <scene_idx> <F0> <F1> <test_stride>
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from truckscenes.utils.data_classes import LidarPointCloud

R, PD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
S, F0, F1, STRIDE = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
V = f"{R}/man-truckscenes/v1.2-mini"


def L(n):
    return json.load(open(f"{V}/{n}.json"))


CAMS = ["CAMERA_LEFT_FRONT", "CAMERA_RIGHT_FRONT"]  # drivestudio cam ids 0, 1
LIDARS = ["LIDAR_TOP_FRONT", "LIDAR_TOP_LEFT", "LIDAR_TOP_RIGHT", "LIDAR_LEFT", "LIDAR_RIGHT", "LIDAR_REAR"]
HUMAN = ["animal", "human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.construction_worker",
         "human.pedestrian.personal_mobility", "human.pedestrian.police_officer", "human.pedestrian.stroller",
         "human.pedestrian.wheelchair", "vehicle.bicycle", "vehicle.motorcycle"]
VEHICLE = ["vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.car", "vehicle.construction",
           "vehicle.emergency.ambulance", "vehicle.emergency.police", "vehicle.trailer", "vehicle.truck",
           "vehicle.other", "vehicle.train"]
DYNAMIC = HUMAN + VEHICLE  # = v1 preprocess

sensor = {s["token"]: s for s in L("sensor")}
cal = {c["token"]: dict(c, channel=sensor[c["sensor_token"]]["channel"]) for c in L("calibrated_sensor")}
pose = {p["token"]: p for p in L("ego_pose")}
samples = {s["token"]: s for s in L("sample")}
cat = {c["token"]: c["name"] for c in L("category")}
inst_cat = {i["token"]: cat[i["category_token"]] for i in L("instance")}
scene = L("scene")[S]
keys, t = [], scene["first_sample_token"]
while t:
    keys.append(samples[t])
    t = samples[t]["next"]
toks = {s["token"] for s in keys}
sds = {}
for x in L("sample_data"):
    if x["sample_token"] in toks:
        sds.setdefault(cal[x["calibrated_sensor_token"]]["channel"], []).append(x)
for v in sds.values():
    v.sort(key=lambda x: x["timestamp"])
kts = [s["timestamp"] for s in keys]
N = 4  # same 10 Hz timeline as the v1 preprocess
ts = np.array([int(kts[i] + j * (kts[i + 1] - kts[i]) / (N + 1)) for i in range(len(kts) - 1) for j in range(N + 1)]
              + [kts[-1]], np.int64)


def closest(ch, f):
    return sds[ch][int(np.argmin(np.abs(np.array([x["timestamp"] for x in sds[ch]]) - ts[f])))]


def se3(r, tr):
    T = np.eye(4)
    T[:3, :3] = Quaternion(r).rotation_matrix
    T[:3, 3] = tr
    return T


def world_T_ego(x):
    return se3(pose[x["ego_pose_token"]]["rotation"], pose[x["ego_pose_token"]]["translation"])


def ego_T_sensor(x):
    return se3(cal[x["calibrated_sensor_token"]]["rotation"], cal[x["calibrated_sensor_token"]]["translation"])


frames = list(range(F0, F1 + 1))
test = [f for f in frames if f % STRIDE == 0 and f != F0]  # = drivestudio's test frames 40..112
origin = world_T_ego(closest("LIDAR_TOP_FRONT", F0))[:3, 3].copy()
O = np.eye(4)
O[:3, 3] = -origin
os.makedirs(f"{OUT}/images", exist_ok=True)
os.makedirs(f"{OUT}/lidar", exist_ok=True)
meta = dict(scene=scene["name"], scene_idx=S, frames=frames, test_frames=test, origin=origin.tolist(),
            cameras=[], lidars=[], boxes=[])

# ---- cameras
maxdev = 0.0
for ci, ch in enumerate(CAMS):
    for f in frames:
        x = closest(ch, f)
        T = world_T_ego(x) @ ego_T_sensor(x)
        Tp = np.loadtxt(f"{PD}/extrinsics/{f:03d}_{ci}.txt")
        maxdev = max(maxdev, float(np.abs(T - Tp).max()))
        im = Image.open(f"{PD}/images/{f:03d}_{ci}.jpg").convert("RGB")
        W, H = im.size
        w, h = int(W / 3), int(H / 3)
        im.resize((w, h), Image.BILINEAR).save(f"{OUT}/images/{f:03d}_{ci}.png")
        K = np.array(cal[x["calibrated_sensor_token"]]["camera_intrinsic"])
        meta["cameras"].append(dict(frame=f, cam=ci, name=ch, file=f"images/{f:03d}_{ci}.png", c2w=(O @ T).tolist(),
                                    fx=K[0, 0] * w / W, fy=K[1, 1] * h / H, cx=K[0, 2] * w / W, cy=K[1, 2] * h / H,
                                    width=w, height=h, time=x["timestamp"] / 1e6, timeline_time=int(ts[f]) / 1e6))
assert maxdev < 1e-6, f"camera poses differ from processed extrinsics by {maxdev}"
print(f"cameras: {len(meta['cameras'])}, size {w}x{h}, max deviation from processed extrinsics {maxdev:.2e}")

# ---- lidars (unique sweeps; a sweep is attached to every timeline frame it was picked for)
picked = {}
for ch in LIDARS:
    for f in frames:
        x = closest(ch, f)
        picked.setdefault(x["token"], dict(x=x, ch=ch, frames=[]))["frames"].append(f)
npts = []
for tok, d in picked.items():
    x, ch = d["x"], d["ch"]
    Te = ego_T_sensor(x)
    pc = LidarPointCloud.from_file(f"{R}/man-truckscenes/{x['filename']}")
    p = pc.points[:3].T.astype(np.float64)
    inten = pc.points[3]
    dt = (pc.timestamps.astype(np.int64).ravel() - int(x["timestamp"])) / 1e6
    pe = p @ Te[:3, :3].T + Te[:3, 3]
    own = (pe[:, 0] > -18) & (pe[:, 0] < 7) & (np.abs(pe[:, 1]) < 2.6) & (pe[:, 2] < 4.5)  # = v1
    keep = ~own & (np.linalg.norm(pe[:, :2], axis=1) < 120.0)
    arr = np.c_[p[keep], inten[keep], dt[keep]].astype(np.float32)
    npts.append(len(arr))
    fn = f"lidar/{ch}_{x['timestamp']}.npy"
    np.save(f"{OUT}/{fn}", arr)
    meta["lidars"].append(dict(name=ch, file=fn, l2w=(O @ world_T_ego(x) @ Te).tolist(), time=x["timestamp"] / 1e6,
                               frames=d["frames"], eval=any(f in test for f in d["frames"])))
meta["lidars"].sort(key=lambda d: (LIDARS.index(d["name"]), d["time"]))
print(f"lidar sweeps: {len(picked)} ({np.mean(npts):.0f} pts each after own-truck/range filter); "
      f"eval sweeps {sum(d['eval'] for d in meta['lidars'])}")

# ---- boxes: keyframes within the window time range +- 1 s
t0, t1 = ts[F0] - 1_000_000, ts[F1] + 1_000_000
for b in L("sample_annotation"):
    s = samples.get(b["sample_token"])
    if s is None or b["sample_token"] not in toks or not (t0 <= s["timestamp"] <= t1):
        continue
    c = inst_cat[b["instance_token"]]
    if c not in DYNAMIC:
        continue
    meta["boxes"].append(dict(inst=b["instance_token"], label=c, time=s["timestamp"] / 1e6,
                              center=(np.array(b["translation"]) - origin).tolist(), wlh=b["size"], rot=b["rotation"]))
print(f"boxes: {len(meta['boxes'])} keyframe annotations, {len({b['inst'] for b in meta['boxes']})} instances")
json.dump(meta, open(f"{OUT}/meta.json", "w"))
print("test frames", test)
