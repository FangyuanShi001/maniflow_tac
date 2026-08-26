from typing import Dict
import copy

import numpy as np
import torch
import zarr
from termcolor import cprint

from maniflow.common.pytorch_util import dict_apply
from maniflow.common.replay_buffer import ReplayBuffer
from maniflow.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from maniflow.dataset.base_dataset import BaseDataset
from maniflow.model.common.normalizer import LinearNormalizer


XENSEWS_ATTACH_FROM_LOCAL = {
    "left_tactile": np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    ),
    "right_tactile": np.array(
        [
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    ),
}


ONLINE_MIX_MODES = {"aligned_mixed_ee", "aligned_vt_ee", "vt", "mixed"}
DATA_ATTACH_PRESETS = {"data", "hdf5", "hdf5_attach_to_init", "from_data", "attach_to_init"}


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _as_list(value, default=None):
    if value is None:
        value = default
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    return list(value)


def _quat_wxyz_to_matrix(quat):
    quat = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = quat / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _pose_to_matrix(pose):
    pose = np.asarray(pose, dtype=np.float32).reshape(-1)
    if pose.shape[0] != 7:
        raise ValueError(f"Expected pose shape (7,), got {pose.shape}")
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = _quat_wxyz_to_matrix(pose[3:7])
    mat[:3, 3] = pose[:3]
    return mat


def _matrix_from_cfg(cfg):
    mat_cfg = _cfg_get(cfg, "matrix", None)
    if mat_cfg is not None:
        return np.asarray(mat_cfg, dtype=np.float32).reshape(4, 4)
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = _quat_wxyz_to_matrix(_as_list(_cfg_get(cfg, "rotation_wxyz", None), [1.0, 0.0, 0.0, 0.0]))
    mat[:3, 3] = np.asarray(_as_list(_cfg_get(cfg, "translation", None), [0.0, 0.0, 0.0]), dtype=np.float32)
    return mat


def _transform_xyz(points, transform):
    points = np.asarray(points, dtype=np.float32)
    points = points.reshape(-1, points.shape[-1])
    xyz = points[:, :3]
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def _fps_sample(points, num_points):
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    selected = np.empty((num_points,), dtype=np.int64)
    min_dist = np.full((len(points),), np.inf, dtype=np.float32)
    farthest = 0
    for i in range(num_points):
        selected[i] = farthest
        diff = xyz - xyz[farthest]
        dist = np.sum(diff * diff, axis=1)
        min_dist = np.minimum(min_dist, dist)
        farthest = int(np.argmax(min_dist))
    return points[selected]


def _sample_points(points, num_points, method="linspace"):
    points = np.asarray(points, dtype=np.float32).reshape(-1, points.shape[-1])
    if num_points <= 0 or len(points) == num_points:
        return points
    if len(points) == 0:
        return np.zeros((num_points, points.shape[1]), dtype=np.float32)
    if len(points) < num_points:
        idx = np.arange(num_points) % len(points)
        return points[idx]
    method = str(method).lower()
    if method == "random":
        idx = np.random.permutation(len(points))[:num_points]
    elif method == "fps":
        return _fps_sample(points, num_points)
    else:
        idx = np.linspace(0, len(points) - 1, num_points).astype(np.int64)
    return points[idx]


def _unique_keep_order(keys):
    out = []
    for key in keys:
        if key not in out:
            out.append(key)
    return out


class UniVTACPointCloudDataset(BaseDataset):
    """UniVTAC point-cloud dataset with optional loader-side visual+tactile mixing.

    Direct mode reads data/point_cloud as before. Online VT modes read raw visual
    and tactile point clouds plus poses/states, align both modalities to EE frame,
    concatenate them, sample XYZ, and return obs.point_cloud.
    """

    def __init__(
        self,
        zarr_path,
        horizon=1,
        pad_before=0,
        pad_after=0,
        seed=42,
        val_ratio=0.0,
        max_train_episodes=None,
        task_name=None,
        state_key="auto",
        pointcloud_mode="single",
        pointcloud_key="auto",
        pointcloud_num_points=2048,
        mixed_sample_method="linspace",
        visual_pointcloud_key="auto",
        tactile_pointcloud_key="auto",
        camera_pose_key="auto",
        ee_pose_key="auto",
        tactile_pose_source="ee_gripper_state",
        left_tactile_pose_key="auto",
        right_tactile_pose_key="auto",
        left_tactile_attach_to_init_key="auto",
        right_tactile_attach_to_init_key="auto",
        gripper_state_key="auto",
        gripper_joint_indices=(7, 8),
        tactile_attach_preset="xensews",
        left_tactile_mount=None,
        right_tactile_mount=None,
        **kwargs,
    ):
        super().__init__()
        self.task_name = task_name
        self.zarr_path = zarr_path
        self.zarr_root = zarr.open(zarr_path, mode="r")
        self.data_group = self.zarr_root["data"]
        self.state_key = self._resolve_state_key(zarr_path, state_key)
        self.pointcloud_mode = str(pointcloud_mode).lower()
        self.pointcloud_num_points = int(pointcloud_num_points)
        self.mixed_sample_method = mixed_sample_method
        self.tactile_pose_source = str(tactile_pose_source).lower()
        self.gripper_joint_indices = tuple(int(i) for i in _as_list(gripper_joint_indices, [7, 8]))
        self.tactile_attach_preset = str(tactile_attach_preset).lower()
        self.uses_data_attach_to_init = self.tactile_attach_preset in DATA_ATTACH_PRESETS
        self.attach_from_local = self._load_tactile_attach(self.tactile_attach_preset)
        self.left_tactile_mount = left_tactile_mount
        self.right_tactile_mount = right_tactile_mount
        self.online_mixing = False

        keys = [self.state_key, "action"]
        if self.pointcloud_mode in ONLINE_MIX_MODES:
            try:
                keys.extend(self._configure_online_mixing(
                    visual_pointcloud_key=visual_pointcloud_key,
                    tactile_pointcloud_key=tactile_pointcloud_key,
                    camera_pose_key=camera_pose_key,
                    ee_pose_key=ee_pose_key,
                    left_tactile_pose_key=left_tactile_pose_key,
                    right_tactile_pose_key=right_tactile_pose_key,
                    left_tactile_attach_to_init_key=left_tactile_attach_to_init_key,
                    right_tactile_attach_to_init_key=right_tactile_attach_to_init_key,
                    gripper_state_key=gripper_state_key,
                ))
                self.online_mixing = True
            except KeyError as exc:
                self.pointcloud_key = self._resolve_data_key(
                    pointcloud_key,
                    ["point_cloud"],
                    "Point cloud",
                )
                self._log(
                    "Falling back to pre-mixed data/{} because raw VT keys are missing: {}".format(
                        self.pointcloud_key,
                        exc,
                    )
                )
                keys.append(self.pointcloud_key)
        else:
            self.pointcloud_key = self._resolve_data_key(
                pointcloud_key,
                ["point_cloud", "pointcloud/visual", "visual_point_cloud", "point_cloud_visual"],
                "Point cloud",
            )
            keys.append(self.pointcloud_key)

        cprint(f"Loading UniVTACPointCloudDataset from {zarr_path}", "green")
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path,
            keys=_unique_keep_order(keys),
        )
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_mask = ~val_mask
        if max_train_episodes is None:
            max_train_episodes = self.replay_buffer.n_episodes - np.sum(val_mask)
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed,
        )

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
        )
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.train_episodes_num = int(np.sum(train_mask))
        self.val_episodes_num = int(np.sum(val_mask))

    @staticmethod
    def _dataset_exists(root, key):
        try:
            root[key]
            return True
        except Exception:
            return False

    @classmethod
    def _resolve_state_key(cls, zarr_path, state_key):
        if state_key != "auto":
            return state_key
        root = zarr.open(zarr_path, mode="r")
        data = root["data"]
        for candidate in ["state", "agent_pos"]:
            if cls._dataset_exists(data, candidate):
                return candidate
        raise KeyError(f"No data/state or data/agent_pos found in {zarr_path}")

    def _resolve_data_key(self, key, candidates, label):
        if key != "auto":
            if not self._dataset_exists(self.data_group, key):
                raise KeyError(f"{label} dataset does not exist under data/: {key}")
            return key
        for candidate in candidates:
            if self._dataset_exists(self.data_group, candidate):
                return candidate
        raise KeyError(f"None of these {label} keys exist under data/: {candidates}")

    def _configure_online_mixing(
        self,
        visual_pointcloud_key,
        tactile_pointcloud_key,
        camera_pose_key,
        ee_pose_key,
        left_tactile_pose_key,
        right_tactile_pose_key,
        left_tactile_attach_to_init_key,
        right_tactile_attach_to_init_key,
        gripper_state_key,
    ):
        self.visual_key = self._resolve_data_key(
            visual_pointcloud_key,
            ["pointcloud/visual", "visual_point_cloud", "point_cloud_visual", "visual"],
            "Visual point cloud",
        )
        self.tactile_key = self._resolve_data_key(
            tactile_pointcloud_key,
            ["pointcloud/tactile", "tactile_point_cloud", "point_cloud_tactile", "tactile"],
            "Tactile point cloud",
        )
        self.camera_pose_key = self._resolve_data_key(
            camera_pose_key,
            ["camera_pose", "observation/head/pose", "observation/global/pose", "observation/camera/pose", "head_pose"],
            "Camera pose",
        )
        self.ee_pose_key = self._resolve_data_key(
            ee_pose_key,
            ["ee_pose", "embodiment/ee", "ee"],
            "EE pose",
        )
        keys = [self.visual_key, self.tactile_key, self.camera_pose_key, self.ee_pose_key]
        if self.tactile_pose_source == "explicit_pose":
            self.left_tactile_pose_key = self._resolve_data_key(
                left_tactile_pose_key,
                ["left_tactile_pose", "tactile/left_tactile/pose"],
                "Left tactile pose",
            )
            self.right_tactile_pose_key = self._resolve_data_key(
                right_tactile_pose_key,
                ["right_tactile_pose", "tactile/right_tactile/pose"],
                "Right tactile pose",
            )
            keys.extend([self.left_tactile_pose_key, self.right_tactile_pose_key])
            if self.uses_data_attach_to_init:
                self.left_tactile_attach_to_init_key = self._resolve_data_key(
                    left_tactile_attach_to_init_key,
                    ["left_tactile_attach_to_init", "tactile/left_tactile/attach_to_init"],
                    "Left tactile attach_to_init",
                )
                self.right_tactile_attach_to_init_key = self._resolve_data_key(
                    right_tactile_attach_to_init_key,
                    ["right_tactile_attach_to_init", "tactile/right_tactile/attach_to_init"],
                    "Right tactile attach_to_init",
                )
                keys.extend([self.left_tactile_attach_to_init_key, self.right_tactile_attach_to_init_key])
        elif self.tactile_pose_source == "ee_gripper_state":
            self.gripper_state_key = self.state_key if gripper_state_key == "auto" else self._resolve_data_key(
                gripper_state_key,
                [self.state_key, "agent_pos", "state", "gripper_state"],
                "Gripper state",
            )
            keys.append(self.gripper_state_key)
        else:
            raise ValueError(f"Unsupported tactile_pose_source: {self.tactile_pose_source}")
        return keys

    def _log(self, message):
        cprint(message, "yellow")

    @staticmethod
    def _load_tactile_attach(preset):
        preset = str(preset).lower()
        if preset in DATA_ATTACH_PRESETS:
            return None
        if preset == "identity":
            eye = np.eye(4, dtype=np.float32)
            return {"left_tactile": eye, "right_tactile": eye}
        if preset == "xensews":
            return {k: v.copy() for k, v in XENSEWS_ATTACH_FROM_LOCAL.items()}
        raise ValueError(f"Unsupported tactile_attach_preset: {preset}")

    def _ee_from_tactile_attach(self, gripper_state, name):
        if name == "left_tactile":
            cfg = self.left_tactile_mount
            default_index = self.gripper_joint_indices[0]
            default_axis = [0.0, 1.0, 0.0]
        else:
            cfg = self.right_tactile_mount
            default_index = self.gripper_joint_indices[1]
            default_axis = [0.0, -1.0, 0.0]

        mat = _matrix_from_cfg(cfg)
        index = int(_cfg_get(cfg, "joint_index", default_index))
        scale = float(_cfg_get(cfg, "joint_scale", 1.0))
        offset = float(_cfg_get(cfg, "joint_offset", 0.0))
        axis = np.asarray(_as_list(_cfg_get(cfg, "slide_axis", None), default_axis), dtype=np.float32)
        norm = np.linalg.norm(axis)
        if norm > 1e-8:
            axis = axis / norm

        state = np.asarray(gripper_state, dtype=np.float32).reshape(-1)
        if index >= len(state):
            raise IndexError(f"gripper joint index {index} is out of range for state shape {state.shape}")
        mat[:3, 3] += axis * (float(state[index]) * scale + offset)
        return mat

    def _build_aligned_mixed_frame(
        self,
        visual,
        tactile,
        camera_pose,
        ee_pose,
        gripper_state,
        left_pose=None,
        right_pose=None,
        left_attach_to_init=None,
        right_attach_to_init=None,
    ):
        world_from_camera = _pose_to_matrix(camera_pose)
        world_from_ee = _pose_to_matrix(ee_pose)
        ee_from_world = np.linalg.inv(world_from_ee).astype(np.float32)
        visual_xyz = _transform_xyz(visual, ee_from_world @ world_from_camera)

        tactile = np.asarray(tactile, dtype=np.float32).reshape(-1, tactile.shape[-1])
        if tactile.shape[1] >= 4:
            finger_ids = np.rint(tactile[:, 3]).astype(np.int32)
        else:
            finger_ids = np.zeros((len(tactile),), dtype=np.int32)
            finger_ids[len(tactile) // 2:] = 1

        tactile_parts = []
        specs = [
            (0, "left_tactile", left_pose, left_attach_to_init),
            (1, "right_tactile", right_pose, right_attach_to_init),
        ]
        for finger_id, name, explicit_pose, attach_to_init in specs:
            mask = finger_ids == finger_id
            if not np.any(mask):
                continue
            if self.tactile_pose_source == "explicit_pose":
                world_from_attach = _pose_to_matrix(explicit_pose)
            else:
                ee_from_attach = self._ee_from_tactile_attach(gripper_state, name)
                world_from_attach = world_from_ee @ ee_from_attach
            if self.uses_data_attach_to_init:
                if attach_to_init is None:
                    raise KeyError(f"Missing attach_to_init for {name}; export it or use a fixed tactile_attach_preset.")
                attach_from_local = np.linalg.inv(np.asarray(attach_to_init, dtype=np.float32).reshape(4, 4)).astype(np.float32)
            else:
                attach_from_local = self.attach_from_local[name]
            world_from_local = world_from_attach @ attach_from_local
            ee_from_local = ee_from_world @ world_from_local
            tactile_parts.append(_transform_xyz(tactile[mask], ee_from_local))

        if tactile_parts:
            mixed = np.concatenate([visual_xyz] + tactile_parts, axis=0)
        else:
            mixed = visual_xyz
        return _sample_points(mixed, self.pointcloud_num_points, self.mixed_sample_method)

    def _build_aligned_mixed_sequence(self, sample):
        visual = sample[self.visual_key]
        tactile = sample[self.tactile_key]
        camera_pose = sample[self.camera_pose_key]
        ee_pose = sample[self.ee_pose_key]
        gripper_state = sample[self.gripper_state_key] if self.tactile_pose_source == "ee_gripper_state" else sample[self.state_key]
        left_pose = sample[self.left_tactile_pose_key] if self.tactile_pose_source == "explicit_pose" else [None] * len(visual)
        right_pose = sample[self.right_tactile_pose_key] if self.tactile_pose_source == "explicit_pose" else [None] * len(visual)
        left_attach_to_init = (
            sample[self.left_tactile_attach_to_init_key]
            if self.tactile_pose_source == "explicit_pose" and self.uses_data_attach_to_init
            else [None] * len(visual)
        )
        right_attach_to_init = (
            sample[self.right_tactile_attach_to_init_key]
            if self.tactile_pose_source == "explicit_pose" and self.uses_data_attach_to_init
            else [None] * len(visual)
        )
        return np.stack(
            [
                self._build_aligned_mixed_frame(
                    visual[i],
                    tactile[i],
                    camera_pose[i],
                    ee_pose[i],
                    gripper_state[i],
                    left_pose[i],
                    right_pose[i],
                    left_attach_to_init[i],
                    right_attach_to_init[i],
                )
                for i in range(len(visual))
            ],
            axis=0,
        ).astype(np.float32)

    def _build_aligned_mixed_all(self):
        sample = {
            self.visual_key: self.replay_buffer[self.visual_key],
            self.tactile_key: self.replay_buffer[self.tactile_key],
            self.camera_pose_key: self.replay_buffer[self.camera_pose_key],
            self.ee_pose_key: self.replay_buffer[self.ee_pose_key],
            self.state_key: self.replay_buffer[self.state_key],
        }
        if self.tactile_pose_source == "ee_gripper_state":
            sample[self.gripper_state_key] = self.replay_buffer[self.gripper_state_key]
        else:
            sample[self.left_tactile_pose_key] = self.replay_buffer[self.left_tactile_pose_key]
            sample[self.right_tactile_pose_key] = self.replay_buffer[self.right_tactile_pose_key]
            if self.uses_data_attach_to_init:
                sample[self.left_tactile_attach_to_init_key] = self.replay_buffer[self.left_tactile_attach_to_init_key]
                sample[self.right_tactile_attach_to_init_key] = self.replay_buffer[self.right_tactile_attach_to_init_key]
        return self._build_aligned_mixed_sequence(sample)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask,
        )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode="limits", **kwargs):
        point_cloud = self._build_aligned_mixed_all() if self.online_mixing else self.replay_buffer[self.pointcloud_key]
        data = {
            "point_cloud": point_cloud,
            "agent_pos": self.replay_buffer[self.state_key][...],
            "action": self.replay_buffer["action"],
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        point_cloud = self._build_aligned_mixed_sequence(sample) if self.online_mixing else sample[self.pointcloud_key].astype(np.float32)
        return {
            "obs": {
                "point_cloud": point_cloud.astype(np.float32),
                "agent_pos": sample[self.state_key].astype(np.float32),
            },
            "action": sample["action"].astype(np.float32),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return dict_apply(data, torch.from_numpy)
