"""Full-image PSNR of PNG renders (<frame:03d>_<cam>.png) against the SAME GT as tools/per_instance_from_renders.py
(drivestudio test split of the window run) -> one number per method computed identically.
run from the drivestudio root (drivestudio env, LD_LIBRARY_PATH=/usr/lib/wsl/lib):
  python fullimg_psnr.py <window run config.yaml> name=<renders dir> [name=<renders dir> ...]"""
import os
import sys

sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.driving_dataset import DrivingDataset

cfg = OmegaConf.load(sys.argv[1])
runs = [a.split("=", 1) for a in sys.argv[2:]]
dataset = DrivingDataset(data_cfg=cfg.data)
split = dataset.test_image_set
start = int(cfg.data.get("start_timestep", 0))
res = {n: [] for n, _ in runs}
with torch.no_grad():
    for i in range(len(split)):
        img, cam = split.get_image(i, 1)
        gt = img["pixels"].float().cpu().numpy()
        f = int(img["frame_idx"].flatten()[0]) + start
        c = int(cam["cam_id"].flatten()[0])
        for n, d in runs:
            r = cv2.cvtColor(cv2.imread(os.path.join(d, f"{f:03d}_{c}.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            assert r.shape == gt.shape, (n, r.shape, gt.shape)
            res[n].append(float(((r - gt) ** 2).mean()))
for n, _ in runs:
    m = np.array(res[n])
    print(f"{n:28s} {len(m)} images  mean-of-image PSNR {np.mean(-10 * np.log10(m)):6.2f}  pooled PSNR {-10 * np.log10(m.mean()):6.2f}")
