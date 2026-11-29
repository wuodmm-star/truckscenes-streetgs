"""Save ground truth / render / error images of chosen frames of a finished run (for looking at failure cases).

Each output PNG stacks: ground truth, render, |error| (x3, vehicle-mask outline in red), and the rigid (vehicle)
nodes rendered alone on green.
Indices are positions in the chosen split, as in the "i" column of tools/per_image_metrics.py output.

run from the drivestudio root (drivestudio env; on WSL also LD_LIBRARY_PATH=/usr/lib/wsl/lib):
  python <this> --ckpt <run>/checkpoint_final.pth --split train --idx 278 132 --out <dir>
"""
import argparse, os, sys

sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from datasets.driving_dataset import DrivingDataset
from utils.misc import import_str


def outline(mask):
    m = mask.astype(bool)
    e = m.copy()
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=["test", "train"]); ap.add_argument("--idx", type=int, nargs="+", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = OmegaConf.load(os.path.join(os.path.dirname(a.ckpt), "config.yaml"))
    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3), device=torch.device("cuda"))
    trainer.resume_from_checkpoint(ckpt_path=a.ckpt, load_only_model=True)
    trainer.set_eval()
    split = dataset.test_image_set if a.split == "test" else dataset.train_image_set
    ds = trainer._get_downscale_factor(); os.makedirs(a.out, exist_ok=True)
    with torch.no_grad():
        for i in a.idx:
            img, cam = split.get_image(i, ds)
            img = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in img.items()}
            cam = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in cam.items()}
            res = trainer(img, cam)
            rgb = res["rgb"].clamp(0., 1.).cpu().numpy()
            green = np.array([0, 177, 64], np.float32) / 255
            op = res["RigidNodes_opacity"].cpu().numpy() if "RigidNodes_opacity" in res else np.zeros_like(rgb[..., :1])
            rig = res["RigidNodes_rgb"].clamp(0., 1.).cpu().numpy() if "RigidNodes_rgb" in res else np.zeros_like(rgb)
            rigid = rig * op + green * (1 - op)
            gt = img["pixels"].cpu().numpy()
            err = np.clip(np.abs(rgb - gt) * 3, 0, 1)
            if "vehicle_masks" in img:
                o = outline(img["vehicle_masks"].cpu().numpy()); err[o] = [1, 0, 0]
            fi = int(img["frame_idx"].flatten()[0]); ci = int(cam["cam_id"].flatten()[0])
            Image.fromarray((np.concatenate([gt, rgb, err, rigid], 0) * 255).astype(np.uint8)).save(
                f"{a.out}/{a.tag}{a.split}_{i:03d}_f{fi:03d}_c{ci}.png")
            print("saved", i, "frame", fi, "cam", ci)


if __name__ == "__main__":
    main()
