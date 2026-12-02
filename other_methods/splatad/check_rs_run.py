"""19-point pre-flight check of a SplatAD rolling-shutter run (window 32-112, 8k) against the baseline
local_w32_actorcap5000 (official SplatAD + per-actor seed cap 5000, 8001 steps, rolling_shutter_time 0).
The ONLY allowed difference to the baseline config is rolling_shutter_time (+ the experiment name).
usage (neurad venv): python check_rs_run.py <new config.yml> <baseline config.yml> <expected rs (s)> <neurad root> <data dir>"""
import json
import re
import subprocess
import sys
from pathlib import Path

new_p, base_p, rs, root, data = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
txt, base = new_p.read_text(), base_p.read_text()
n = bad = 0


def chk(name, ok, info=""):
    global n, bad
    n += 1
    bad += not ok
    print(f"{n:2d}. {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{info}]" if info else ""))


def val(key, t=None):
    m = re.search(rf"^\s*{re.escape(key)}: (.*)$", t or txt, re.M)
    return m.group(1).strip() if m else None


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True, cwd=root,
                          env={"GIT_CONFIG_GLOBAL": "/dev/null", "PATH": "/usr/bin:/bin"}).stdout


# --- code: same as the baseline run
st = sh("git -c safe.directory='*' status --short").split("\n")
mod = sorted(l[3:] for l in st if l.startswith(" M"))
chk("modified official files = lidars.py, dataparser_configs.py, splatad.py only",
    mod == ["nerfstudio/cameras/lidars.py", "nerfstudio/configs/dataparser_configs.py", "nerfstudio/models/splatad.py"], str(mod))
d = sh("git -c safe.directory='*' diff nerfstudio/models/splatad.py | grep '^[-+][^-+]'")
chk("splatad.py diff = only the gated per-actor cap", "max_num_seed_points_per_actor" in d and len(d.splitlines()) <= 12,
    f"{len(d.splitlines())} changed lines")
d = sh("git -c safe.directory='*' diff nerfstudio/cameras/lidars.py | grep '^-[^-]'")
chk("lidars.py: no official line removed (additive patch)", d.strip() == "", d[:80])
chk("method_configs.py untouched", "method_configs.py" not in " ".join(st))
code = [root / "nerfstudio/models/splatad.py", root / "nerfstudio/cameras/lidars.py",
        root / "nerfstudio/configs/dataparser_configs.py", root / "nerfstudio/data/dataparsers/truckscenes_dataparser.py",
        root / "nerfstudio/data/dataparsers/ad_dataparser.py", root / "nerfstudio/cameras/camera_optimizers.py"]
t0 = base_p.stat().st_mtime
newer = [p.name for p in code if p.stat().st_mtime > t0]
chk("code not modified since the baseline run started", not newer, str(newer))

# --- config: identical to the baseline except rolling_shutter_time
dl = [l for l in __import__("difflib").unified_diff(base.splitlines(), txt.splitlines(), lineterm="", n=0)
      if l[:1] in "+-" and not l.startswith(("+++", "---"))]
other = [l for l in dl if not re.match(r"^[-+]\s*(experiment_name|rolling_shutter_time):", l)]
chk("config.yml == baseline except experiment_name + rolling_shutter_time", not other, "; ".join(other)[:200])
chk(f"rolling_shutter_time == {rs}", val("rolling_shutter_time") is not None and abs(float(val("rolling_shutter_time")) - rs) < 1e-9,
    val("rolling_shutter_time"))
chk("time_to_center_pixel 0.0 (image time = centre row; learned offset under RS 0 was ~1 ms)", val("time_to_center_pixel") == "0.0")
chk("max_num_iterations 8001 (= baseline)", val("max_num_iterations") == "8001")
chk("seed caps: static 2000000, per actor 5000, MCMC cap 5000000", val("max_num_seed_points") == "2000000"
    and val("max_num_seed_points_per_actor") == "5000" and val("mcmc_cap_max") == "5000000")
chk("compensate_rs_camera true (otherwise the shutter time is ignored)", val("compensate_rs_camera") == "true")
m = re.search(r"camera_velocity_optimizer:.*?\n\s+enabled: (\w+)", txt, re.S)
chk("camera velocity optimizer enabled (official)", m is not None and m.group(1) == "true")
chk("machine seed 42 (= baseline)", val("seed") == "42" and val("seed", base) == "42")

# --- data: the same export as the baseline
meta_p, tab_p = data / "meta.json", data / "lidar_tables.json"
chk("export (meta.json, lidar_tables.json) not modified since the baseline run", meta_p.stat().st_mtime < t0 and tab_p.stat().st_mtime < t0)
meta = json.load(open(meta_p))
chk("window frames 32..112 (81), test frames 40..112 step 8", meta["frames"][0] == 32 and meta["frames"][-1] == 112
    and len(meta["frames"]) == 81 and meta["test_frames"] == list(range(40, 113, 8)))
sizes = {(c["width"], c["height"]) for c in meta["cameras"]}
chk("2 front cameras at 660x314 = StreetGS GT", {c["name"] for c in meta["cameras"]} == {"CAMERA_LEFT_FRONT", "CAMERA_RIGHT_FRONT"}
    and sizes == {(660, 314)}, str(sizes))
chk("6 lidars, 60 eval sweeps held out", len({l["name"] for l in meta["lidars"]}) == 6 and sum(l["eval"] for l in meta["lidars"]) == 60)

# --- machine
q = subprocess.run("pgrep -f '[q]ueue_step2_report.sh|[t]ools/train.py'", shell=True, capture_output=True, text=True).stdout
chk("no StreetGS training on the GPU at the same time", q.strip() == "", q.strip()[:80])
free = subprocess.run("df --output=avail -B1G $HOME | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
chk("disk >= 20 GB free", int(free) >= 20, f"{free} GB")
print(f"== {n} checks, {bad} FAIL")
sys.exit(1 if bad else 0)
