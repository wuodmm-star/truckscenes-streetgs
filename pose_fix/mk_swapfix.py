"""TruckScenes ego-pose axis fix, closed form (no LiDAR registration, no image): the dataset's quaternion applies roll / pitch on the world side, so
    R_true = Rz(psi) R_ds Rz(psi)^T      (psi = heading of R_ds; the heading itself is correct)
Optional --cab: the cameras and LiDARs are mounted on the cab, the ego pose describes the chassis: additionally rotate the rig by cab IMU minus chassis IMU
(roll, pitch; 100 Hz, interpolated at the image time, scene mean removed) about the midpoint of the front cameras.
Everything moves rigidly per frame: P(f) = T_true(f) T_ds(f)^-1 applied to extrinsics, lidar_pose and the boxes (box(f) of the frame, also fixed by P(f);
fine for a slowly varying P).  usage: python mk_swapfix.py <scene> <out root name> [--cab]"""
import argparse, json, os, shutil
import numpy as np
from scipy.spatial.transform import Rotation as Rot
ap = argparse.ArgumentParser(); ap.add_argument("scene", type=int); ap.add_argument("name"); ap.add_argument("--cab", action="store_true"); a = ap.parse_args(); s = a.scene
H = os.path.expanduser("~"); R0 = f"{H}/gs/drivestudio/data/truckscenes"; SRC, DST = f"{R0}/processed_10Hz/mini/{s:03d}", f"{R0}/{a.name}/mini/{s:03d}"; assert not os.path.exists(DST), DST
M = f"{H}/gs/data/truckscenes_raw/man-truckscenes/v1.2-mini"; L = lambda n: json.load(open(f"{M}/{n}.json"))
se = {x["token"]: x["channel"] for x in L("sensor")}; cal = {c["token"]: c for c in L("calibrated_sensor")}; toks = {x["token"] for x in L("sample") if x["scene_token"] == L("scene")[s]["token"]}
x0 = sorted([x for x in L("sample_data") if x["sample_token"] in toks and se[cal[x["calibrated_sensor_token"]]["sensor_token"]] == "CAMERA_LEFT_FRONT"], key=lambda x: x["timestamp"]); c0 = cal[x0[0]["calibrated_sensor_token"]]
R_ec, t_ec = Rot.from_quat(np.array(c0["rotation"])[[1, 2, 3, 0]]).as_matrix(), np.array(c0["translation"]); F = len(os.listdir(f"{SRC}/lidar_pose")); tv = np.array([x["timestamp"] for x in x0])
keys = np.array(sorted(x["timestamp"] for x in L("sample") if x["token"] in toks)); N = 4
ts = np.array([int(keys[i] + j * (keys[i + 1] - keys[i]) / (N + 1)) for i in range(len(keys) - 1) for j in range(N + 1)] + [keys[-1]])[:F]; tim = np.array([tv[int(np.argmin(np.abs(tv - t)))] for t in ts])
imu = {}
for nm in ("cabin", "chassis"):
    r = L(f"ego_motion_{nm}"); t = np.array([x["timestamp"] for x in r]); o = np.argsort(t); imu[nm] = {k: (t[o], np.unwrap(np.array([x[k] for x in r])[o])) for k in ("roll", "pitch")}
d = np.zeros((F, 3))
for j, k in ((0, "roll"), (1, "pitch")):
    x = np.interp(tim, *imu["cabin"][k]) - np.interp(tim, *imu["chassis"][k]); d[:, j] = x - x.mean()
P = {}
for f in range(F):
    E0 = np.loadtxt(f"{SRC}/extrinsics/{f:03d}_0.txt"); Rd = E0[:3, :3] @ R_ec.T; te = E0[:3, 3] - Rd @ t_ec; psi = np.arctan2(Rd[1, 0], Rd[0, 0]); Z = Rot.from_euler("z", psi).as_matrix(); Rs = Z @ (Rd @ Z.T)
    Td = np.eye(4); Td[:3, :3] = Rd; Td[:3, 3] = te; Ts = np.eye(4); Ts[:3, :3] = Rs; Ts[:3, 3] = te
    if a.cab: C = np.eye(4); piv = t_ec.copy(); Rc = Rot.from_rotvec(d[f]).as_matrix(); C[:3, :3] = Rc; C[:3, 3] = piv - Rc @ piv; Ts = Ts @ C
    P[f] = Ts @ np.linalg.inv(Td)
os.makedirs(DST)
for e in os.listdir(SRC):
    if e not in ("extrinsics", "lidar_pose", "instances", "check"): os.symlink(f"{SRC}/{e}", f"{DST}/{e}")
for e in ("extrinsics", "lidar_pose", "instances"): os.makedirs(f"{DST}/{e}")
for fn in os.listdir(f"{SRC}/extrinsics"): np.savetxt(f"{DST}/extrinsics/{fn}", P[int(fn[:3])] @ np.loadtxt(f"{SRC}/extrinsics/{fn}"))
for fn in os.listdir(f"{SRC}/lidar_pose"): np.savetxt(f"{DST}/lidar_pose/{fn}", P[int(fn[:3])] @ np.loadtxt(f"{SRC}/lidar_pose/{fn}"))
info = json.load(open(f"{SRC}/instances/instances_info.json"))
for o in info.values():
    fa = o["frame_annotations"]; fa["obj_to_world"] = [(P[f] @ np.array(T)).tolist() for f, T in zip(fa["frame_idx"], fa["obj_to_world"])]
json.dump(info, open(f"{DST}/instances/instances_info.json", "w")); shutil.copy(f"{SRC}/instances/frame_instances.json", f"{DST}/instances/frame_instances.json")
json.dump(dict(scene=s, cab=a.cab, cab_deg_std=np.degrees(d.std(0)).tolist()), open(f"{DST}/posefix.json", "w"))
rot = [np.degrees(np.linalg.norm(Rot.from_matrix(P[f][:3, :3]).as_rotvec())) for f in P]; print(f"scene {s}: {F} frames -> {DST}; rig rotation correction {np.mean(rot):.2f} deg mean, max {np.max(rot):.2f}; cab IMU std (deg) {np.round(np.degrees(d.std(0)), 3).tolist()}")
