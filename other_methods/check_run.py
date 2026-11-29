"""19-point check of one SurfaceGS window run (TruckScenes scene 4 -> Waymo layout), run while the previous window trains.
PASS = verified, FAIL = wrong (fix before the run starts / kill it), WAIT = only checkable once the run reaches its
7000-iteration eval.   usage: python check_run.py <start_frame> <end_frame>"""
import ast, glob, json, os, re, subprocess, sys
import numpy as np, yaml
from PIL import Image

s, e = int(sys.argv[1]), int(sys.argv[2])
D = "/root/bzdata/004"; REPO = "/root/gs/SurfaceGS"; CFG = f"{REPO}/configs/waymo/017.yaml"
SCRIPT = "/root/gs/surf_windows2.sh"
RUN = f"/root/bzout/surfacegs_s4_w{s}"; LOG = f"/root/out/logs/train_surfacegs_2cams_s4_win49_w{s}.log"
DS = "/root/gs/drivestudio/data/truckscenes/processed_10Hz/mini/004"
REF = "/workspace/results/streetgs_2cams_s4_fast_nooob_8k_cloud/config.yaml"
ALLOWED = {"source_path", "model_path", "cam_num", "camera_list", "start_time", "end_time", "testhold", "undistort"}
frames = list(range(s, e + 1)); cams = [0, 1]
W, H = 660, 314
n = 0; bad = 0


def chk(name, ok, info=""):
    global n, bad
    n += 1; bad += ok is False
    print(f"{n:2d}. {'PASS' if ok else ('WAIT' if ok is None else 'FAIL')}  {name}" + (f"  [{info}]" if info else ""), flush=True)


sh = open(SCRIPT).read()
cfg = yaml.safe_load(open(CFG))
train_line = re.search(r"python train\.py --config (\S+)(.*?)> \$L", sh, re.S)
over = dict(re.findall(r"(\w+)=(\S+)", train_line.group(2)))
log_args = None
if os.path.exists(LOG):
    try: log_args = ast.literal_eval(open(LOG).readline().strip())
    except Exception: log_args = None

# 1 official config untouched, only the two loader files patched
st = subprocess.run(["git", "-C", REPO, "status", "--short"], capture_output=True, text=True).stdout.split("\n")
mod = sorted(l[3:] for l in st if l.strip())
chk("official config 017.yaml untouched; only loader files patched", train_line.group(1) == "configs/waymo/017.yaml"
    and mod == ["scene/drivex_waymo_loader.py", "utils/waymo_utils.py"], f"modified: {mod}")
# 2 command line overrides only data/split keys
chk("command line overrides only data/camera/split keys", set(over) == ALLOWED, f"{sorted(over)}")
# 3 every other setting in the running log equals the official config
if log_args is None:
    chk("log settings == official config (except overrides)", None, "run not started")
else:
    diff = [k for k, v in cfg.items() if k not in ALLOWED and k in log_args and log_args[k] != v]
    chk("log settings == official config (except overrides)", not diff and log_args.get("start_time") == s
        and log_args.get("end_time") == e, f"diff {diff}; log start/end {log_args.get('start_time')}/{log_args.get('end_time')}")
# 4 window length = authors' sequence length (start/end inclusive)
L0 = cfg["end_time"] - cfg["start_time"] + 1
chk("window length == authors' length", e - s + 1 == L0, f"ours {e - s + 1}, authors {L0} ({cfg['start_time']}-{cfg['end_time']})")
# 5 windows tile the whole scene without gap / overlap
wins = [tuple(map(int, w.split())) for w in re.findall(r'"(\d+ \d+)"', sh.split("for w in")[1].split(";")[0])]
nfr = len(glob.glob(f"{D}/images/*_0.png"))
tiled = wins[0][0] == 0 and wins[-1][1] == nfr - 1 and all(b[0] == a[1] + 1 for a, b in zip(wins, wins[1:]))
chk("windows cover frames 0..last exactly once", tiled and (s, e) in wins, f"{wins}, scene frames {nfr}")
# 6 image size env + files
envok = "BZ_NCAM=2" in sh and "BZ_HW=314,660" in sh
sizes = {Image.open(f"{D}/images/{f:06d}_{c}.png").size for f in frames for c in cams}
chk("BZ_NCAM=2 / BZ_HW=314,660 set and all images 660x314", envok and sizes == {(W, H)}, f"{sizes}")
# 7 cameras
chk("cam_num=2, camera_list=[0,1], both cams present for every frame", over.get("cam_num") == "2"
    and over.get("camera_list") == "[0,1]" and all(os.path.exists(f"{D}/images/{f:06d}_{c}.png") for f in frames for c in cams))
# 8 test split = drivestudio's (absolute frame % 8 == 0, frame > 0)
ld = open(f"{REPO}/scene/drivex_waymo_loader.py").read()
ref = yaml.safe_load(open(REF))
stride = ref["data"]["pixel_source"]["test_image_stride"]
exp_test = [f for f in frames if f % 8 == 0 and f > 0]
chk("test split rule = drivestudio's (absolute frames, stride 8)", over.get("testhold") == "8" and stride == 8
    and "(args.start_time + idx // args.cam_num) % args.testhold == 0" in ld, f"expected test frames {exp_test}")
# 9 the run actually holds out exactly those frames
tdir = sorted(glob.glob(f"{RUN}/eval/test_*_render"))
if not tdir:
    chk("rendered test views == expected test frames", None, "no eval yet")
else:
    got = sorted((int(os.path.basename(p)[:-5]) + s, int(os.path.basename(p)[-5])) for p in glob.glob(f"{tdir[0]}/*.png"))
    chk("rendered test views == expected test frames", got == sorted((f, c) for f in exp_test for c in cams), f"{got[:4]}...")
# 10 saved GT of the run == our image at the absolute frame (offset + no resize)
er = f"{RUN}/eval/exp_record"
if not os.path.isdir(er):
    chk("run's GT render == source image at absolute frame", None, "no eval yet")
else:
    pairs = [(np.asarray(Image.open(f"{er}/{f - s:03d}_{c}_gt_rgbs.png").convert("RGB"), np.int16),
              np.asarray(Image.open(f"{D}/images/{f:06d}_{c}.png").convert("RGB"), np.int16)) for f in exp_test for c in cams]
    if any(a.shape != b.shape for a, b in pairs):   # SurfaceGS trains coarse-to-fine: the 7000-it eval is at 1/8 size
        chk("run's GT render == source image at absolute frame", None, f"eval at reduced size {pairs[0][0].shape[:2]}")
    else:
        mx = max(int(np.abs(a - b).max()) for a, b in pairs)
        chk("run's GT render == source image at absolute frame", mx <= 1, f"max pixel diff {mx}")
# 11 source image == drivestudio's GT (same jpg, same bilinear resize)
f = exp_test[0]
mx = max(int(np.abs(np.asarray(Image.open(f"{DS}/images/{f:03d}_{c}.jpg").convert("RGB").resize((W, H), Image.BILINEAR), np.int16)
                    - np.asarray(Image.open(f"{D}/images/{f:06d}_{c}.png").convert("RGB"), np.int16)).max()) for c in cams)
chk("source image == drivestudio GT pixels", mx == 0, f"frame {f}, max diff {mx}")
# 12 intrinsics scaled exactly like drivestudio
W0, H0 = Image.open(f"{DS}/images/{f:03d}_0.jpg").size
ok = True
for c in cams:
    fx, fy, cx, cy = np.loadtxt(f"{DS}/intrinsics/{c}.txt")[:4]
    ok &= np.allclose(np.loadtxt(f"{D}/intrinsics/{c}.txt")[:4], [fx * W / W0, fy * H / H0, cx * W / W0, cy * H / H0], rtol=1e-6)
chk("intrinsics == drivestudio's scaled to 660x314", bool(ok), f"orig {W0}x{H0}")
# 13 sky masks
chk("sky masks present (both names) for every frame/cam", all(os.path.exists(f"{D}/sky_mask/{f:06d}_{c}.png")
    and os.path.exists(f"{D}/sky_mask/{f:03d}_{c}.png") for f in frames for c in cams))
# 14 object masks
shp = {np.load(f"{D}/seg_npy/{f:06d}_{c}.npy").shape for f in frames for c in cams}
chk("object masks (seg_npy) present, 314x660", shp == {(H, W)}, f"{shp}")
# 15 LiDAR
z = np.load(f"{D}/pointcloud.npz", allow_pickle=True)
pc, pr = z["pointcloud"].item(), z["camera_projection"].item()
npts = [len(pc.get(f, [])) for f in frames]
chk("LiDAR present for every frame, projections valid", min(npts) > 1000 and all(len(pr[f]) == len(pc[f]) for f in frames)
    and set(np.unique(np.concatenate([pr[f][:, 0] for f in frames]))) <= {-1, 0, 1}, f"min points {min(npts)}")
# 16 tracks
info = json.load(open(f"{DS}/instances/instances_info.json"))
want = {fr for o in info.values() for fr in o["frame_annotations"]["frame_idx"] if s <= fr <= e}
have = {int(l.split()[0]) for l in open(f"{D}/track/track_info.txt").readlines()[1:] if s <= int(l.split()[0]) <= e}
chk("boxes present for every window frame that has objects", want == have, f"{len(have)} frames with boxes")
# 17 GPU memory
peaks = [float(m) for p in glob.glob("/root/bzout/surfacegs_s4_w*/mem.log") for m in re.findall(r"峰值显存: ([\d.]+)", open(p).read())]
chk("GPU peak of SurfaceGS windows < 20 GB (24 GB card)", bool(peaks) and max(peaks) < 20, f"peak {max(peaks) if peaks else '?'} GB")
# 18 disk
fr_root = os.statvfs("/root"); free_root = fr_root.f_bavail * fr_root.f_frsize / 1e9
used_ws = int(subprocess.run(["du", "-sb", "/workspace"], capture_output=True, text=True).stdout.split()[0]) / 1e9
chk("disk: container >= 5 GB free, volume <= 13 GB used (7 GB kept for final save)", free_root >= 5 and used_ws <= 13,
    f"container free {free_root:.1f} GB, volume used {used_ws:.1f}/20 GB")
# 19 post-processing chain
alive = lambda pat: subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0
d = ref["data"]
chk("rename +start, scoring ref = scene 4 / all frames, autostop + final_save alive",
    "10#$fr + s" in sh and d["scene_idx"] == 4 and d["start_timestep"] == 0 and d["end_timestep"] == -1
    and alive("[a]utostop.sh") and alive("[f]inal_save.sh"))
print(f"== window {s}-{e}: {n} checks, {bad} FAIL", flush=True)
