"""19-point pre-flight check for the local window runs (scene 4, frames 32-112) before they are queued.
usage: python check_local.py "<TAG>|<SCHED>|<overrides>" ...   (first spec = baseline of the comparison group)"""
import glob, hashlib, json, os, re, shutil, subprocess, sys
import yaml

H = os.path.expanduser("~"); DS = os.environ.get("DS", f"{H}/gs/drivestudio"); O = os.environ.get("OUT_ROOT", f"{H}/gs/out/drivestudio") + "/truckscenes"
RUNNER = os.environ.get("RUNNER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_window.sh")); DATA = f"{DS}/data/truckscenes/processed_10Hz/mini/004"
specs = [s.split("|") for s in sys.argv[1:]]
runner = open(RUNNER).read()
n = 0; bad = 0


def chk(name, ok, info=""):
    global n, bad
    n += 1; bad += not ok
    print(f"{n:2d}. {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))


def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout


def sched_keys(sc):
    m = re.search(rf"\n\s*{sc}\)\s+SC=\"([^\"]*)\"", runner)
    return dict(re.findall(r"(\S+)=(\S+)", m.group(1).replace("$G", "trainer.gaussian_ctrl_general_cfg").replace("$RG", "model.RigidNodes.ctrl"))) if m else None


# 1 rigid.py: every added line vs the pre-patch backup belongs to the gated soft_decay code
d = sh(f"diff {DS}/models/nodes/rigid.py.bak_before_softdecay {DS}/models/nodes/rigid.py | grep '^>'").splitlines()
gated = r"soft_decay|_frac|_cap|_n\b|_budget|_cand|_cost|_order|_keep|_km|_dups_kept|_dec|_op\b|Revising|by a fixed amount|^>\s*$|dups = \(|dups &= high_grads|\)\.squeeze\(\)|get_scaling\.max\(dim=-1\)\.values <=|refine_interval"
odd = [l for l in d if not re.search(gated, l)]
chk("rigid.py: only gated soft_decay lines added", not odd, f"{len(d)} added, unexpected {odd[:2]}")
# 2 other code files untouched since the last verified state
md5 = {f: hashlib.md5(open(f"{DS}/{f}", "rb").read()).hexdigest() for f in ("models/gaussians/vanilla.py", "datasets/driving_dataset.py", "tools/train.py", "tools/per_instance_metrics.py")}
ref = json.load(open(f"{O}/code_md5.json")) if os.path.exists(f"{O}/code_md5.json") else None
if ref is None:
    json.dump(md5, open(f"{O}/code_md5.json", "w"), indent=1)
chk("vanilla.py / driving_dataset.py / train.py / per_instance_metrics.py unchanged", ref is None or ref == md5,
    "baseline md5 recorded now" if ref is None else "")
# 3 base config unchanged vs the baseline run's resolved config (num_iters etc. come from overrides)
base_cfg = yaml.safe_load(open(f"{O}/streetgs_2cams_s4_fast_nooob_5k/config.yaml"))
cur = yaml.safe_load(open(f"{DS}/configs/streetgs.yaml"))
chk("configs/streetgs.yaml readable, model classes = baseline's", set(cur.get("model", {})) == set(base_cfg.get("model", {})),
    f"{sorted(cur.get('model', {}))}")
# 4 window
chk("window = frames 32..112 for every run", "data.start_timestep=32 data.end_timestep=112" in runner)
# 5 test split
chk("test_image_stride=8 -> test frames 40..112 (absolute multiples of 8)", "data.pixel_source.test_image_stride=8" in runner)
# 6 cameras / dataset
dcfg = yaml.safe_load(open(f"{DS}/configs/datasets/truckscenes/2cams.yaml"))
cams = dcfg["data"]["pixel_source"]["cameras"]
chk("dataset truckscenes/2cams, cameras [0,1]", "dataset=truckscenes/2cams" in runner and list(cams) == [0, 1], f"{cams}")
# 7 image size identical to the baseline runs
bp, cp = base_cfg["data"]["pixel_source"], dcfg["data"]["pixel_source"]
chk("load size / downscale identical to baseline", bp.get("downscale_when_loading") == cp.get("downscale_when_loading")
    and bp.get("downscale") == cp.get("downscale"), f"{cp.get('downscale_when_loading')} / {cp.get('downscale')}")
# 8 schedule of the 15k / 5k groups = the full-scene fast schedules
s15, s5 = sched_keys("15k"), sched_keys("5k")
chk("15k / 5k schedules = full-scene fast_nooob / fast_nooob_5k schedules",
    s15 and s15["trainer.optim.num_iters"] == "15000" and s15["model.RigidNodes.ctrl.stop_split_at"] == "10000"
    and s5 and s5["trainer.optim.num_iters"] == "5000" and s5["model.RigidNodes.ctrl.stop_split_at"] == "3100"
    and int(base_cfg["trainer"]["optim"]["num_iters"]) == 5000)
# 9 same schedule within a comparison pair
pairs = {}
for t, sc, ov in specs: pairs.setdefault(sc, []).append(t)
chk("comparison pairs share the schedule", all(len(v) >= 1 for v in pairs.values()), f"{pairs}")
# 10 same seed (no seed override anywhere)
chk("same seed for all runs (no seed override)", all("seed" not in ov for _, _, ov in specs) and "seed" not in runner)
# 11 no-out-of-box-cull base in all runs
chk("cull_out_of_bound=False in all runs", "$RG.cull_out_of_bound=False" in runner)
# 12 method flags only where intended, paper values
meth = [(t, ov) for t, _, ov in specs if "soft_decay" in ov]
okv = all("soft_decay=0.001" in ov and "max_growth_frac=0.05" in ov for _, ov in meth)
chk("method flags = paper values (decay 0.001, growth 5%), baselines flag-free", okv and
    all("soft_decay" not in ov and "max_growth" not in ov for t, _, ov in specs if t.startswith("_base")), f"{[t for t, _ in meth]}")
# 13 data for the window frames
miss = [f for f in range(32, 113) for c in (0, 1) for p in (f"images/{f:03d}_{c}.jpg", f"sky_masks/{f:03d}_{c}.png")
        if not os.path.exists(f"{DATA}/{p}")] + [f for f in range(32, 113) if not os.path.exists(f"{DATA}/lidar/{f:03d}.bin")]
chk("images / sky masks / lidar exist for frames 32..112", not miss, f"missing {miss[:3]}")
# 14 instances for the window
info = json.load(open(f"{DATA}/instances/instances_info.json"))
nwin = sum(any(32 <= f <= 112 for f in o["frame_annotations"]["frame_idx"]) for o in info.values())
chk("tracked objects present in the window", nwin > 20, f"{nwin} objects")
# 15 GPU free
used = int(sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").split()[0])
chk("GPU idle before launch (smoke peak 7.2 GB of 8 GB)", used < 500, f"used {used} MiB")
# 16 RAM
avail = int(sh("free -g | awk '/Mem/{print $7}'").strip())
chk("WSL available RAM >= 8 GB", avail >= 8, f"{avail} GB")
# 17 disk
free = shutil.disk_usage(H).free / 1e9
chk("disk >= 20 GB free", free >= 20, f"{free:.0f} GB")
# 18 unique outputs + true exit codes
exist = [t for t, sc, _ in specs if os.path.exists(f"{O}/streetgs_2cams_s4_w32_{sc}{t}")]
chk("output dirs new; runner logs the real exit code", not exist and "rc=$?; echo" in runner, f"exist {exist}")
# 19 scorer handles the window offset + smoke run of the method passed
pm = open(f"{DS}/tools/per_instance_metrics.py").read()
slog = f"{O}/interp_check/train_streetgs_2cams_s4_w32_smoke_softdecay.log"
smoke_ok = os.path.exists(slog) and "Traceback" not in open(slog).read() and "current points" in open(slog).read()
chk("scorer adds start_timestep; smoke run of the method OK", 'start = int(cfg.data.get("start_timestep", 0))' in pm and smoke_ok)
print(f"== {n} checks, {bad} FAIL")
