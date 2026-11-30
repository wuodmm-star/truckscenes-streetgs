"""Data parser for MAN TruckScenes, reading the export of export_splatad.py (one scene window):
  <data>/meta.json            cameras (c2w OpenCV, intrinsics for the stored image size, times), lidar sweeps
                              (sensor-to-world, times, eval flag), 2 Hz keyframe boxes, test frames
  <data>/images/FFF_C.png     images, already resized exactly like drivestudio (660x314)
  <data>/lidar/<LIDAR>_<t>.npy  (N, 5) float32 x, y, z (sensor frame), intensity (0..1), per-point time offset (s)
  <data>/lidar_tables.json    fitted elevation tables of the 4 uniform 64-beam lidars (see lidars.py TRUCKSCENES_*)
Train/eval split = the drivestudio window split: eval cameras = the test frames (every 8th timeline frame), eval lidar
sweeps = the sweeps picked for those frames. TruckScenes boxes are nuScenes-style (x-forward, wlh).
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Type, Union

import numpy as np
import pyquaternion
import torch
from torch import Tensor

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.lidars import Lidars, LidarType
from nerfstudio.data.dataparsers.ad_dataparser import (
    DUMMY_DISTANCE_VALUE,
    OPENCV_TO_NERFSTUDIO,
    ADDataParser,
    ADDataParserConfig,
)

WLH_TO_LWH = np.array([[0, 1.0, 0, 0], [-1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])  # = nuScenes
ALL_LIDARS = ("LIDAR_TOP_FRONT", "LIDAR_TOP_LEFT", "LIDAR_TOP_RIGHT", "LIDAR_LEFT", "LIDAR_RIGHT", "LIDAR_REAR")
LIDAR_TYPES = {
    "LIDAR_LEFT": LidarType.PANDAR64,  # elevation -25..+15 non-uniform, 0.2 deg azimuth = Hesai Pandar64 (checked on data)
    "LIDAR_RIGHT": LidarType.PANDAR64,
    "LIDAR_TOP_FRONT": LidarType.TRUCKSCENES_TOP_FRONT,
    "LIDAR_TOP_LEFT": LidarType.TRUCKSCENES_TOP_LEFT,
    "LIDAR_TOP_RIGHT": LidarType.TRUCKSCENES_TOP_RIGHT,
    "LIDAR_REAR": LidarType.TRUCKSCENES_REAR,
}
# rigid classes = the drivestudio v1 vehicle classes (+ bicycle/motorcycle, rigid in nuScenes too)
ALLOWED_RIGID_CLASSES = (
    "vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.car", "vehicle.construction", "vehicle.emergency.ambulance",
    "vehicle.emergency.police", "vehicle.trailer", "vehicle.truck", "vehicle.other", "vehicle.train",
    "vehicle.bicycle", "vehicle.motorcycle",
)
ALLOWED_DEFORMABLE_CLASSES = ("human.pedestrian",)


@dataclass
class TruckScenesDataParserConfig(ADDataParserConfig):
    """MAN TruckScenes (exported window) config."""

    _target: Type = field(default_factory=lambda: TruckScenes)
    data: Path = Path("data/splatad_tsc/004_w32")
    """Directory of the exported window (meta.json, images/, lidar/, lidar_tables.json)."""
    sequence: str = "004_w32"
    cameras: Tuple[str, ...] = ("CAMERA_LEFT_FRONT", "CAMERA_RIGHT_FRONT")
    """Which cameras to use (only these two are exported)."""
    lidars: Tuple[str, ...] = ALL_LIDARS
    """Which lidars to use."""
    annotation_interval: float = 0.5
    """TruckScenes boxes are annotated on the 2 Hz keyframes."""
    include_deformable_actors: bool = False
    """Humans as deformable actors (none in the scenes used so far)."""
    rolling_shutter_time: float = 0.0
    """Camera rolling shutter time (s). Unknown for TruckScenes -> 0 (global shutter) unless set."""
    time_to_center_pixel: float = 0.0
    """Offset of the centre row relative to the image timestamp (s)."""


@dataclass
class TruckScenes(ADDataParser):
    """MAN TruckScenes data parser (exported window)."""

    config: TruckScenesDataParserConfig

    @property
    def actor_transform(self) -> Tensor:
        """TruckScenes boxes are x-forward (like nuScenes) -> rotate to x-right."""
        return torch.from_numpy(WLH_TO_LWH)

    def _meta(self) -> Dict:
        if not hasattr(self, "_meta_cache"):
            self._meta_cache = json.load(open(self.config.data / "meta.json"))
            tables = (self.config.data / "lidar_tables.json").absolute()
            os.environ.setdefault("NEURAD_TRUCKSCENES_LIDAR_TABLES", str(tables))
        return self._meta_cache

    def _get_cameras(self) -> Tuple[Cameras, List[Path]]:
        meta = self._meta()
        test = set(meta["test_frames"])
        rows = [c for name in self.config.cameras for c in meta["cameras"] if c["name"] == name]
        assert rows, f"no cameras {self.config.cameras} in the export"
        poses = np.array([c["c2w"] for c in rows], np.float64)
        poses[:, :3, :3] = poses[:, :3, :3] @ OPENCV_TO_NERFSTUDIO
        idxs = torch.tensor([self.config.cameras.index(c["name"]) for c in rows]).int().unsqueeze(-1)
        cameras = Cameras(
            fx=torch.tensor([c["fx"] for c in rows], dtype=torch.float32),
            fy=torch.tensor([c["fy"] for c in rows], dtype=torch.float32),
            cx=torch.tensor([c["cx"] for c in rows], dtype=torch.float32),
            cy=torch.tensor([c["cy"] for c in rows], dtype=torch.float32),
            height=torch.tensor([c["height"] for c in rows]).int(),
            width=torch.tensor([c["width"] for c in rows]).int(),
            camera_to_worlds=torch.from_numpy(poses[:, :3, :4]).float(),
            camera_type=CameraType.PERSPECTIVE,
            times=torch.tensor([c["time"] for c in rows], dtype=torch.float64),
            metadata={"sensor_idxs": idxs,
                      "is_eval": torch.tensor([c["frame"] in test for c in rows]).reshape(-1, 1).bool()},
        )
        return cameras, [self.config.data / c["file"] for c in rows]

    def _get_lidars(self) -> Tuple[Lidars, List[Path]]:
        meta = self._meta()
        rows = [d for name in self.config.lidars for d in meta["lidars"] if d["name"] == name]
        poses = torch.tensor(np.array([d["l2w"] for d in rows]), dtype=torch.float64)  # float32 later
        lidars = Lidars(
            lidar_to_worlds=poses[:, :3, :4],
            lidar_type=torch.tensor([LIDAR_TYPES[d["name"]].value for d in rows]).int().unsqueeze(-1),
            assume_ego_compensated=True,  # same assumption as the drivestudio data (see the cross-lidar check)
            times=torch.tensor([d["time"] for d in rows], dtype=torch.float64),
            metadata={"sensor_idxs": torch.tensor([self.config.lidars.index(d["name"]) for d in rows]).int().unsqueeze(-1),
                      "is_eval": torch.tensor([d["eval"] for d in rows]).reshape(-1, 1).bool()},
            valid_lidar_distance_threshold=DUMMY_DISTANCE_VALUE / 2,
        )
        return lidars, [self.config.data / d["file"] for d in rows]

    def _read_lidars(self, lidars: Lidars, filepaths: List[Path]) -> List[Tensor]:
        pcs = [torch.from_numpy(np.load(str(f)).astype(np.float32)) for f in filepaths]  # x,y,z,intensity,t
        lidars.lidar_to_worlds = lidars.lidar_to_worlds.float()
        return pcs

    def _get_actor_trajectories(self) -> List[Dict]:
        trajs = defaultdict(list)
        for b in sorted(self._meta()["boxes"], key=lambda b: b["time"]):
            pose = np.eye(4)
            pose[:3, :3] = pyquaternion.Quaternion(b["rot"]).rotation_matrix
            pose[:3, 3] = np.array(b["center"])
            trajs[b["inst"]].append(dict(pose=pose @ WLH_TO_LWH, wlh=np.array(b["wlh"]), label=b["label"], time=b["time"]))
        allowed: Set[str] = set(ALLOWED_RIGID_CLASSES)
        if self.config.include_deformable_actors:
            allowed.update(ALLOWED_DEFORMABLE_CLASSES)
        out = []
        for inst, tl in trajs.items():
            poses = torch.from_numpy(np.stack([t["pose"] for t in tl]).astype(np.float32))
            times = torch.from_numpy(np.array([t["time"] for t in tl]))
            dims = torch.from_numpy(np.array([t["wlh"] for t in tl]).astype(np.float32)).max(0).values
            dynamic = (poses[:, :2, 3].std(dim=0) > 0.50).any()  # = nuScenes parser
            label = tl[0]["label"]
            if not dynamic or not any(label == c or label.startswith(c + ".") for c in allowed):
                continue
            out.append(dict(uuid=inst, label=label, poses=poses, timestamps=times, dims=dims, stationary=False,
                            symmetric="human" not in label, deformable="human" in label))
        return out

    def _get_train_eval_indices(self, sensors: Union[Cameras, Lidars]) -> Tuple[Tensor, Tensor]:
        is_eval = sensors.metadata.pop("is_eval").squeeze(-1)
        return (~is_eval).nonzero(as_tuple=True)[0], is_eval.nonzero(as_tuple=True)[0]
