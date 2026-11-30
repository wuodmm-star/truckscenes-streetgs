"""Render the TEST images of a drivestudio checkpoint to <out>/<frame:03d>_<cam>.png (uint8, same rounding as any PNG
render) -> used to validate tools/per_instance_from_renders.py against per_instance_metrics.py on the same checkpoint.
run from the drivestudio root: python dump_ds_renders.py <ckpt> <out_dir>"""
import os
import sys

sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str

ckpt, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt), "config.yaml"))
dataset = DrivingDataset(data_cfg=cfg.data)
trainer = import_str(cfg.trainer.type)(
    **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
    num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
    test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3), device=torch.device("cuda"))
trainer.resume_from_checkpoint(ckpt_path=ckpt, load_only_model=True)
trainer.set_eval()
start = int(cfg.data.get("start_timestep", 0))
split = dataset.test_image_set
with torch.no_grad():
    for i in range(len(split)):
        img, cam = split.get_image(i, trainer._get_downscale_factor())
        img = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in img.items()}
        cam = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in cam.items()}
        rgb = trainer(img, cam)["rgb"].clamp(0., 1.).cpu().numpy()
        f = int(img["frame_idx"].flatten()[0]) + start
        c = int(cam["cam_id"].flatten()[0])
        cv2.imwrite(f"{out}/{f:03d}_{c}.png", cv2.cvtColor((rgb * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
print("wrote", len(split), "renders to", out)
