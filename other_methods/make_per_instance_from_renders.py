"""create tools/per_instance_from_renders.py from tools/per_instance_metrics.py: identical scoring (same test images,
same GT pixels, same masks, same per-object regions), but the image comes from a PNG rendered by another method
(<renders>/{frame:03d}_{cam}_rgbs.png, BezierGS/SurfaceGS exp_record naming) instead of a drivestudio model.
usage (drivestudio root): python <this>   then
  python tools/per_instance_from_renders.py --ckpt <any drivestudio run dir>/x.pth --renders <dir> --out x.csv --split test"""
import re
s = open("tools/per_instance_metrics.py").read()
a = s.index("    trainer = import_str(cfg.trainer.type)(")
b = s.index("trainer.set_eval()") + len("trainer.set_eval()\n")
s = s[:a] + "    from PIL import Image  # renders come from files, no model is loaded\n" + s[b:]
s, n1 = re.subn(r"ds = trainer\._get_downscale_factor\(\); rows = \[\]", "ds = 1; rows = []", s)
s, n2 = re.subn(r'rgb = trainer\(img, cam\)\["rgb"\]\.clamp\(0\., 1\.\)',
                '_f = int(img["frame_idx"].flatten()[0]) + start; _c = int(cam["cam_id"].flatten()[0])\n'
                '            rgb = torch.from_numpy(np.asarray(Image.open(os.path.join(a.renders, f"{_f:03d}_{_c}_rgbs.png")).convert("RGB"),'
                ' dtype=np.float32) / 255.).cuda()\n'
                '            assert rgb.shape == img["pixels"].shape, (rgb.shape, img["pixels"].shape)', s)
s, n3 = re.subn(r'(ap\.add_argument\("--ckpt", required=True\);)', r'\1 ap.add_argument("--renders", required=True);', s)
assert n1 == 1 and n2 == 1 and n3 == 1, (n1, n2, n3)
s = s.replace('"""Per-INSTANCE metrics of a finished drivestudio run', '"""[from renders] Per-INSTANCE metrics of a finished drivestudio run', 1)
open("tools/per_instance_from_renders.py", "w").write(s)
print("written tools/per_instance_from_renders.py")
