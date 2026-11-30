"""Render all EVAL cameras of a trained SplatAD run to <out>/<frame:03d>_<cam>.png (name taken from the exported image
file name, i.e. the absolute timeline frame and drivestudio cam id) and print SplatAD's own PSNR per image.
usage (neurad-studio venv): python render_splatad.py <run_dir/config.yml> <out_dir>"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nerfstudio.utils.eval_utils import eval_setup

cfg, out = Path(sys.argv[1]), Path(sys.argv[2])
os.makedirs(out, exist_ok=True)
_, pipeline, ckpt, step = eval_setup(cfg, test_mode="test")
names = [Path(f).stem for f in pipeline.datamanager.eval_dataset._dataparser_outputs.image_filenames]
psnrs = []
with torch.no_grad():
    for camera, batch in pipeline.datamanager.fixed_indices_eval_dataloader:
        i = int(camera.metadata["cam_idx"])
        outputs = pipeline.model.get_outputs_for_camera(camera=camera)
        metrics, _ = pipeline.model.get_image_metrics_and_images(outputs, batch)
        rgb = (outputs["rgb"].clamp(0, 1) * 255).round().byte().cpu().numpy()
        Image.fromarray(rgb).save(out / f"{names[i]}.png")
        psnrs.append(float(metrics["psnr"]))
print(f"checkpoint {ckpt} (step {step}): rendered {len(psnrs)} eval images to {out}; SplatAD mean PSNR {np.mean(psnrs):.3f}")
