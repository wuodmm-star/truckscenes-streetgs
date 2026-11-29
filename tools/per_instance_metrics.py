"""Per-INSTANCE metrics of a finished drivestudio run, with each object's speed -> quality vs speed.

drivestudio only reports one "Vehicle-Only PSNR" per split (all vehicle pixels pooled). Here every rendered image is
split into per-object regions and each object gets its own error, together with its speed, its speed relative to the
ego truck and its distance. A summary bins the objects by speed.

Object region in an image = (2D rectangle of the projected 3D box) AND (fine vehicle/human mask). Overlapping objects:
the nearer box wins. Objects with fewer than --min_px pixels (after downscaling) are skipped.
Speeds come from the processed tracks (central difference over the neighbouring frames, real frame times are not
stored, so --fps is used).

run from the drivestudio root (drivestudio env; on WSL also LD_LIBRARY_PATH=/usr/lib/wsl/lib):
  python <this> --ckpt <run>/checkpoint_final.pth --out <run>/per_instance_test.csv [--split train] [--fps 10]
Note: drivestudio renders a TEST frame with each vehicle pose = mean of the optimised poses of the previous and next
frame (models/nodes/rigid.py, in_test_set), TRAIN frames with their own optimised pose.
"""
import argparse, csv, json, os, sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str

BINS = [(0, 1), (1, 5), (5, 15), (15, 25), (25, 99)]  # m/s


def box_corners(o2w, lwh):
    l, w, h = lwh
    c = np.array([[sx * l / 2, sy * w / 2, sz * h / 2] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)])
    return c @ o2w[:3, :3].T + o2w[:3, 3]


def summarise(rows, key="speed"):
    out = []
    for lo, hi in BINS:
        r = [x for x in rows if lo <= abs(x[key]) < hi]
        if not r:
            continue
        mse = np.array([x["mse"] for x in r]); px = np.array([x["px"] for x in r])
        pooled = -10 * np.log10(np.sum(mse * px) / np.sum(px))
        out.append(f"  {key} {lo:>2}-{hi:<2} m/s: {len(r):5d} object-images, {len({(x['inst']) for x in r}):3d} objects, "
                   f"pooled PSNR {pooled:6.2f}, median PSNR {np.median([x['psnr'] for x in r]):6.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--fps", type=float, default=10.0); ap.add_argument("--min_px", type=int, default=100)
    a = ap.parse_args()
    cfg = OmegaConf.load(os.path.join(os.path.dirname(a.ckpt), "config.yaml"))
    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3), device=torch.device("cuda"))
    trainer.resume_from_checkpoint(ckpt_path=a.ckpt, load_only_model=True)
    trainer.set_eval()

    # tracks from the processed scene folder (original world frame, metres)
    d = os.path.join(cfg.data.data_root, f"{int(cfg.data.scene_idx):03d}")
    info = json.load(open(f"{d}/instances/instances_info.json"))
    tracks = {}
    for k, o in info.items():
        fa = o["frame_annotations"]
        tracks[int(k)] = dict(cls=o["class_name"], T={f: np.array(T) for f, T in zip(fa["frame_idx"], fa["obj_to_world"])},
                              S={f: np.array(s) for f, s in zip(fa["frame_idx"], fa["box_size"])})
    start = int(cfg.data.get("start_timestep", 0))

    def velocity(T, f):  # world velocity (m/s) by central difference, one-sided at track ends
        f0, f1 = (f - 1 if f - 1 in T else f), (f + 1 if f + 1 in T else f)
        return np.zeros(3) if f1 == f0 else (T[f1][:3, 3] - T[f0][:3, 3]) * a.fps / (f1 - f0)

    ego_pos = {}
    for fn in os.listdir(f"{d}/extrinsics"):
        if fn.endswith("_0.txt"):
            ego_pos[int(fn[:3])] = np.loadtxt(f"{d}/extrinsics/{fn}")[:3, 3]

    import cv2
    W0 = cv2.imread(os.path.join(d, "images", sorted(os.listdir(f"{d}/images"))[0])).shape[1]
    split = dataset.test_image_set if a.split == "test" else dataset.train_image_set
    ds = trainer._get_downscale_factor(); rows = []
    with torch.no_grad():
        for i in tqdm(range(len(split)), desc=f"per-instance {a.split}"):
            img, cam = split.get_image(i, ds)
            img = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in img.items()}
            cam = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in cam.items()}
            rgb = trainer(img, cam)["rgb"].clamp(0., 1.)
            err = ((rgb - img["pixels"]) ** 2).mean(-1).cpu().numpy()  # (H, W)
            dyn = np.zeros(err.shape, bool)
            for mk in ("vehicle_masks", "human_masks"):
                if mk in img:
                    dyn |= img[mk].bool().cpu().numpy()
            H, W = err.shape
            f = int(img["frame_idx"].flatten()[0]) + start; c = int(cam["cam_id"].flatten()[0])
            c2w = np.loadtxt(f"{d}/extrinsics/{f:03d}_{c}.txt"); w2c = np.linalg.inv(c2w)
            fx, fy, cx, cy = np.loadtxt(f"{d}/intrinsics/{c}.txt")[:4]
            s = W / W0  # intrinsics are for the original image size; scale to the rendered size
            K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
            # paint object ids far -> near so the nearer box wins
            cand = []
            for k, t in tracks.items():
                if f not in t["T"]:
                    continue
                cc = box_corners(t["T"][f], t["S"][f]) @ w2c[:3, :3].T + w2c[:3, 3]
                if np.any(cc[:, 2] < 0.5):
                    continue
                uv = cc @ K.T; uv = uv[:, :2] / uv[:, 2:]
                u0, v0 = np.floor(uv.min(0)).astype(int); u1, v1 = np.ceil(uv.max(0)).astype(int)
                u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, W), min(v1, H)
                if u1 <= u0 or v1 <= v0:
                    continue
                cand.append((float(np.linalg.norm(t["T"][f][:3, 3] @ w2c[:3, :3].T + w2c[:3, 3])), k, u0, v0, u1, v1))
            idmap = np.full(err.shape, -1, int)
            for _, k, u0, v0, u1, v1 in sorted(cand, reverse=True):
                idmap[v0:v1, u0:u1] = k
            idmap[~dyn] = -1
            ego_v = (ego_pos.get(f + 1, ego_pos[f]) - ego_pos.get(f - 1, ego_pos[f])) * a.fps / \
                    max((f + 1 in ego_pos) + (f - 1 in ego_pos), 1)
            for dist, k, *_ in cand:
                m = idmap == k; n = int(m.sum())
                if n < a.min_px:
                    continue
                t = tracks[k]; v = velocity(t["T"], f); heading = t["T"][f][:3, 0]
                mse = float(err[m].mean())
                rows.append(dict(split=a.split, frame=f, cam=c, inst=k, cls=t["cls"], px=n, dist=round(dist, 2),
                                 speed=round(float(np.linalg.norm(v[:2])), 3),
                                 rel_speed=round(float(np.linalg.norm((v - ego_v)[:2])), 3),
                                 along_speed=round(float(v @ heading), 3),
                                 mse=mse, psnr=float(-10 * np.log10(max(mse, 1e-10)))))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} object-images ({len({r['inst'] for r in rows})} objects) in {len(split)} {a.split} images -> {a.out}")
    for key in ("speed", "rel_speed"):
        print("\n".join(summarise(rows, key)))


if __name__ == "__main__":
    main()
