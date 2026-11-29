"""Make the BezierGS / SurfaceGS Waymo loader configurable for TruckScenes (behaviour unchanged when the env vars are
unset): BZ_NCAM (cameras, default 5), BZ_HW "H,W" (image size of the written PNGs = load size, so no resize), and
testhold 8 -> test frames = every 8th frame except frame 0 (drivestudio's test_image_stride=8 split).
usage: python patch_bz.py <repo_dir>"""
import re, sys

repo = sys.argv[1]
HDR = ("import os as _os\n_NCAM = int(_os.environ.get('BZ_NCAM', 5))\n"
       "_HW = [int(x) for x in _os.environ['BZ_HW'].split(',')] if 'BZ_HW' in _os.environ else None\n")


def patch(path, subs):
    s = open(path, encoding="utf-8").read()
    if "_NCAM = int(_os.environ" in s:
        print(f"{path}: already patched"); return
    for pat, rep, need in subs:
        s, n = re.subn(pat, rep, s)
        print(f"{path}: {n}x  {pat[:60]}")
        assert n >= need, f"pattern not found: {pat}"
    assert "from __future__" not in s[:500]
    s = HDR + s          # at the very top: module-level code below may use _NCAM / _HW
    open(path, "w", encoding="utf-8").write(s)


patch(f"{repo}/scene/drivex_waymo_loader.py", [
    (r"ego_cam_poses = \[\[\] for i in range\(5\)\]", "ego_cam_poses = [[] for i in range(_NCAM)]", 1),
    (r"ego_cam_poses = \[np\.array\(ego_cam_poses\[i\]\) for i in range\(5\)\]",
     "ego_cam_poses = [np.array(ego_cam_poses[i]) for i in range(_NCAM)]", 1),
    (r"(\n[ \t]*)ORIGINAL_SIZE = (\[\[1280, 1920\][^\n]*)",
     r"\1ORIGINAL_SIZE = [list(_HW)] * _NCAM if _HW else \2", 1),
    (r"(\n[ \t]*)load_size = \[640, 960\]", r"\1load_size = list(_HW) if _HW else [640, 960]", 1),
    (r"num_seqs = len\(os\.listdir\(image_folder\)\) / 5", "num_seqs = len(os.listdir(image_folder)) / _NCAM", 1),
    (r"if args\.testhold == 10:", "if args.testhold in (8, 10):", 1),
])
patch(f"{repo}/utils/waymo_utils.py", [
    (r"\nimage_heights = (\[[^\n]*)", r"\nimage_heights = [_HW[0]] * _NCAM if _HW else \1", 1),
    (r"\nimage_widths = (\[[^\n]*)", r"\nimage_widths = [_HW[1]] * _NCAM if _HW else \1", 1),
    (r"n_cameras = 5", "n_cameras = _NCAM", 1),
])
print("patched", repo)
