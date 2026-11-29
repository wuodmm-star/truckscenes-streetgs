"""testhold 8 split by ABSOLUTE frame number (so a window start_time>0 keeps drivestudio's test frames 8,16,...,192)."""
import sys, re
p = sys.argv[1] + "/scene/drivex_waymo_loader.py"
s = open(p, encoding="utf-8").read()
if "args.start_time + idx // args.cam_num" in s:
    print(p, "already patched"); sys.exit()
i = s.index("if args.testhold in (8, 10):")
j = s.index("\n    else:", i)
blk = s[i:j]
new = blk.replace("(idx // args.cam_num)", "(args.start_time + idx // args.cam_num)")
assert new.count("args.start_time + idx") == 4, new
open(p, "w", encoding="utf-8").write(s[:i] + new + s[j:])
print(p, "patched (absolute-frame test split)")
