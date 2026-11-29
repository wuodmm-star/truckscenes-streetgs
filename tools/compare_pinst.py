"""paired per-object comparison of per_instance_<split>.csv files of several runs (same data -> same object pixels)"""
import csv, sys, numpy as np
runs = sys.argv[1:]  # name=path
data = {}
for r in runs:
    n, p = r.split("=", 1)
    data[n] = {(int(x["frame"]), int(x["cam"]), int(x["inst"])): x for x in csv.DictReader(open(p))}
names = list(data); keys = set.intersection(*[set(d) for d in data.values()])
base = names[0]
groups = [("same dir, rel<5", lambda x: float(x["rel_speed"]) < 5), ("rel 5-25", lambda x: 5 <= float(x["rel_speed"]) < 25),
          ("oncoming rel>=25", lambda x: float(x["rel_speed"]) >= 25), ("ALL", lambda x: True)]
print(f"{len(keys)} paired object-images; pooled PSNR (pixel-weighted) per group")
print(f"{'group':18s} {'n':>5s} " + " ".join(f"{n:>12s}" for n in names) + "   per-object median gain vs " + base)
for g, f in groups:
    ks = [k for k in keys if f(data[base][k])]
    if not ks: continue
    px = np.array([float(data[base][k]["px"]) for k in ks])
    line = f"{g:18s} {len(ks):5d} "
    for n in names:
        mse = np.array([float(data[n][k]["mse"]) for k in ks]); line += f"{-10*np.log10(np.sum(mse*px)/np.sum(px)):12.2f} "
    gains = []
    for n in names[1:]:
        d = np.array([float(data[n][k]["psnr"]) - float(data[base][k]["psnr"]) for k in ks])
        gains.append(f"{n}: {np.median(d):+.2f} (better in {np.mean(d>0)*100:.0f}%)")
    print(line + "  " + "; ".join(gains))
