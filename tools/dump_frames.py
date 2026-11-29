"""Render chosen frames of a finished drivestudio run to PNG (GT on top, render below), without video compression.

run from the drivestudio root (drivestudio env; on WSL also LD_LIBRARY_PATH=/usr/lib/wsl/lib):
  python <this> --ckpt <run>/checkpoint_final.pth --out <dir> --frames 143,144,145 [--cams 0,1] [--tag name]
Frames in the test split are rendered the way drivestudio evaluates them (vehicle pose from the neighbouring frames).
"""
import argparse, os, sys

sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frames", required=True); ap.add_argument("--cams", default="0"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = OmegaConf.load(os.path.join(os.path.dirname(a.ckpt), "config.yaml"))
    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3), device=torch.device("cuda"))
    trainer.resume_from_checkpoint(ckpt_path=a.ckpt, load_only_model=True)
    trainer.set_eval()
    full = dataset.full_image_set; ds = trainer._get_downscale_factor(); ncam = dataset.pixel_source.num_cams
    test_t = set(int(t) for t in dataset.test_timesteps)
    tag = a.tag or os.path.basename(os.path.dirname(a.ckpt))
    with torch.no_grad():
        for f in [int(x) for x in a.frames.split(",")]:
            for c in [int(x) for x in a.cams.split(",")]:
                img, cam = full.get_image(f * ncam + c, ds)
                assert int(img["frame_idx"].flatten()[0]) == f and int(cam["cam_id"].flatten()[0]) == c
                img = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in img.items()}
                cam = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in cam.items()}
                rgb = trainer(img, cam)["rgb"].clamp(0., 1.)
                to8 = lambda t: cv2.cvtColor((t.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                split = "TEST" if f in test_t else "train"
                cv2.imwrite(os.path.join(a.out, f"{tag}_f{f:03d}_c{c}_{split}.png"), np.vstack([to8(img["pixels"]), to8(rgb)]))
    print("saved to", a.out)


if __name__ == "__main__":
    main()
