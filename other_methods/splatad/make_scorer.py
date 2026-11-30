"""Build tools/per_instance_from_renders.py from tools/per_instance_metrics.py: identical GT / masks / object regions /
speed bins, but the rendered image is read from <render_dir>/<frame:03d>_<cam>.png (absolute frame index) instead of
being rendered by a drivestudio trainer. The drivestudio config (data section) of a window run defines dataset + split.
usage: python make_scorer.py <drivestudio root>"""
import sys

D = sys.argv[1]
s = open(f"{D}/tools/per_instance_metrics.py").read()
old_args = '''    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)'''
new_args = '''    ap.add_argument("--cfg", required=True, help="config.yaml of a drivestudio run with the same data/split")
    ap.add_argument("--renders", required=True, help="dir with <frame:03d>_<cam>.png renders")
    ap.add_argument("--out", required=True)'''
assert s.count(old_args) == 1
s = s.replace(old_args, new_args)
old_trainer = s[s.index('    cfg = OmegaConf.load(os.path.join(os.path.dirname(a.ckpt), "config.yaml"))'):s.index("    trainer.set_eval()\n") + len("    trainer.set_eval()\n")]
s = s.replace(old_trainer, '    cfg = OmegaConf.load(a.cfg)\n    dataset = DrivingDataset(data_cfg=cfg.data)\n')
old_ds = "    ds = trainer._get_downscale_factor(); rows = []"
assert s.count(old_ds) == 1
s = s.replace(old_ds, "    ds = 1; rows = []; nimg = 0")
old_rgb = '''            rgb = trainer(img, cam)["rgb"].clamp(0., 1.)'''
assert s.count(old_rgb) == 1
new_rgb = '''            f_abs = int(img["frame_idx"].flatten()[0]) + start; c_id = int(cam["cam_id"].flatten()[0])
            rp = os.path.join(a.renders, f"{f_abs:03d}_{c_id}.png")
            rgb = torch.from_numpy(cv2.cvtColor(cv2.imread(rp), cv2.COLOR_BGR2RGB)).float().cuda() / 255.0
            assert rgb.shape == img["pixels"].shape, f"render {rp} {tuple(rgb.shape)} vs GT {tuple(img['pixels'].shape)}"
            nimg += 1'''
s = s.replace(old_rgb, new_rgb)
s = s.replace('print(f"{len(rows)} object-images', 'print(f"[from renders, {nimg} images] {len(rows)} object-images')
s = s.replace('"""Per-INSTANCE metrics of a finished drivestudio run',
              '"""[from renders] Same as per_instance_metrics.py but scores PNG renders of another method.\n'
              'Per-INSTANCE metrics of a finished drivestudio run', 1)
assert "trainer" not in s.split("def main")[1].replace("drivestudio trainer", ""), "trainer still referenced"
open(f"{D}/tools/per_instance_from_renders.py", "w").write(s)
print("written tools/per_instance_from_renders.py")
