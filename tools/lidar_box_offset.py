"""Do the LiDAR points of moving objects sit inside their boxes? (processed drivestudio scene)

For every frame and every tracked object, the frame's LiDAR points are moved into the object's box frame
(x = length / heading axis). Points within the box's width and height (ground removed) and up to --margin metres
beyond either end of the box are kept; their median x is the along-track offset of the measured object from its box.
If the LiDAR points were captured at a different instant than the box refers to, the offset grows with the object's
speed: offset = speed * dt, and the fitted slope dt is that time difference.

  python tools/lidar_box_offset.py --scene_dir data/truckscenes/processed_10Hz/mini/003 [--fps 10]
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--margin", type=float, default=4.0); ap.add_argument("--min_pts", type=int, default=15)
    ap.add_argument("--max_dist", type=float, default=60.0)
    a = ap.parse_args(); d = a.scene_dir
    info = json.load(open(f"{d}/instances/instances_info.json"))
    fr = json.load(open(f"{d}/instances/frame_instances.json"))
    tracks = {}
    for k, o in info.items():
        fa = o["frame_annotations"]
        tracks[int(k)] = {f: (np.array(T), np.array(s)) for f, T, s in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"])}
    rows = []  # speed m/s, offset m, n pts, inside-box fraction
    for f in sorted(int(x) for x in fr):
        pose = np.loadtxt(f"{d}/lidar_pose/{f:03d}.txt")
        p = np.fromfile(f"{d}/lidar/{f:03d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        pw = p @ pose[:3, :3].T + pose[:3, 3]
        for k in fr[str(f)]:
            tr = tracks[k]
            if f - 1 not in tr or f + 1 not in tr:
                continue
            T, s = tr[f]
            if np.linalg.norm(T[:3, 3] - pose[:3, 3]) > a.max_dist:
                continue
            v = (tr[f + 1][0][:3, 3] - tr[f - 1][0][:3, 3]) * a.fps / 2      # world velocity
            heading = T[:3, 0]
            speed = float(v @ heading)                                         # signed speed along the box x axis
            q = (pw - T[:3, 3]) @ T[:3, :3]                                    # world -> box frame
            sel = (np.abs(q[:, 1]) < s[1] / 2 + 0.2) & (q[:, 2] > -s[2] / 2 + 0.3) & (q[:, 2] < s[2] / 2 + 0.3) \
                  & (np.abs(q[:, 0]) < s[0] / 2 + a.margin)
            if sel.sum() < a.min_pts:
                continue
            inside = np.abs(q[sel, 0]) < s[0] / 2
            rows.append((speed, float(np.median(q[sel, 0])), int(sel.sum()), float(inside.mean())))
    r = np.array(rows)
    print(f"{len(r)} (frame, object) samples with >= {a.min_pts} points within {a.max_dist} m")
    for lo, hi in [(-99, -15), (-15, -5), (-5, -1), (-1, 1), (1, 5), (5, 15), (15, 99)]:
        m = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if m.sum():
            print(f"  speed {lo:>4}..{hi:<3} m/s: n={int(m.sum()):5d}  median offset {np.median(r[m, 1]):+6.2f} m  "
                  f"share of points inside box {np.mean(r[m, 3]):.2f}")
    mv = np.abs(r[:, 0]) > 2
    if mv.sum() > 10:
        dt = np.sum(r[mv, 0] * r[mv, 1]) / np.sum(r[mv, 0] ** 2)              # least squares offset = speed * dt
        print(f"fit offset = speed * dt over moving samples: dt = {dt * 1000:+.0f} ms "
              f"(positive: points are ahead of the box, i.e. captured later than the box time)")


if __name__ == "__main__":
    main()
