import json
import os
import pickle
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...nvf.datasets.dexycb_single_frame import normalize_image, resize_pad_image


HO3D_TO_MODEL_JOINT_ORDER = [
    0,
    13, 14, 15, 16,
    1, 2, 3, 17,
    4, 5, 6, 18,
    10, 11, 12, 19,
    7, 8, 9, 20,
]

INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER = [
    20,
    3, 2, 1, 0,
    7, 6, 5, 4,
    11, 10, 9, 8,
    15, 14, 13, 12,
    19, 18, 17, 16,
]


def project_points(points_3d, intrinsics):
    fx, fy, cx, cy = intrinsics
    z = np.clip(points_3d[:, 2], 1e-6, None)
    u = fx * points_3d[:, 0] / z + cx
    v = fy * points_3d[:, 1] / z + cy
    return np.stack([u, v], axis=1).astype(np.float32)


def _as_valid_mask(joints_3d, fallback=None):
    valid = (joints_3d[:, 2] > 0) & ~np.isnan(joints_3d).any(axis=1) & ~np.isinf(joints_3d).any(axis=1)
    if fallback is not None:
        valid = valid & np.asarray(fallback, dtype=bool).reshape(-1)
    return valid


class TinyHandSingleFrameDataset(Dataset):
    """Single-frame HO3D/InterHand tiny dataset for NVF fine-tuning.

    Samples are collected in the order stored by the tiny dataset selection files
    or by sorted traversal. No random sub-sampling is used.
    """

    def __init__(
        self,
        dataset,
        data_root,
        split,
        start_index=0,
        max_samples=2000,
        target_size=(256, 256),
        do_augmentation=False,
        z_sign=-1.0,
    ):
        self.dataset = str(dataset).lower()
        self.data_root = Path(data_root)
        self.split = split
        self.start_index = int(start_index)
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.do_augmentation = False if not do_augmentation else bool(do_augmentation)
        self.z_sign = float(z_sign)

        if self.dataset == "ho3d":
            self.samples = self._load_ho3d_samples()
        elif self.dataset in {"interhand", "interhand2.6m", "interhand2m"}:
            self.samples = self._load_interhand_samples()
        else:
            raise ValueError(f"Unsupported tiny dataset: {dataset}")

        if self.start_index:
            self.samples = self.samples[self.start_index:]
        if self.max_samples is not None:
            self.samples = self.samples[: int(self.max_samples)]
        print(f"{self.dataset} {self.split} frames: {len(self.samples)}")

    def _load_ho3d_samples(self):
        split_root = self.data_root / self.split
        selected = self.data_root / f"selected_{self.split}_frames.txt"
        rel_files = []
        if selected.exists():
            rel_files = [line.strip().replace("\\", "/") for line in selected.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            for image_path in sorted(split_root.glob("*/rgb/*.jpg"), key=lambda p: (p.parts[-3], p.name)):
                rel_files.append(str(PurePosixPath(image_path.parts[-3]) / "rgb" / image_path.name))

        samples = []
        for rel in rel_files:
            image_path = split_root / Path(rel)
            meta_path = image_path.parent.parent / "meta" / f"{image_path.stem}.pkl"
            if image_path.exists() and meta_path.exists():
                samples.append({"image_path": image_path, "meta_path": meta_path})
        return samples

    def _load_interhand_samples(self):
        ann_root = self.data_root / self.split
        image_root = self.data_root / "InterHand2.6M_5fps_batch1" / "images" / self.split
        prefix = "InterHand2.6M_train" if self.split == "train" else "InterHand2.6M_evaluation"
        combined_path = ann_root / f"{prefix}_right_hand_16k_combined.json"
        if not combined_path.exists():
            raise FileNotFoundError(combined_path)
        records = json.load(open(combined_path, encoding="utf-8"))
        samples = []
        for record in records:
            image_path = image_root / record["file_name"]
            if image_path.exists():
                samples.append({"image_path": image_path, "record": record})
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_ho3d_item(self, sample):
        with open(sample["meta_path"], "rb") as f:
            meta = pickle.load(f)
        joints_3d = np.asarray(meta["handJoints3D"], dtype=np.float32).copy()
        if joints_3d.shape == (3, 21):
            joints_3d = joints_3d.T.copy()
        if joints_3d.shape != (21, 3):
            raise ValueError(
                f"HO3D sample has no 21-joint ground truth: {sample['meta_path']} "
                f"handJoints3D shape={joints_3d.shape}"
            )
        joints_3d = joints_3d[HO3D_TO_MODEL_JOINT_ORDER].copy()
        joints_3d[:, 2] *= self.z_sign
        cam = np.asarray(meta["camMat"], dtype=np.float32)
        intrinsics = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
        valid_mask = _as_valid_mask(joints_3d)
        return sample["image_path"], joints_3d, intrinsics, valid_mask

    def _load_interhand_item(self, sample):
        record = sample["record"]
        joints_3d = np.asarray(record["right_hand_joints_camera_m"], dtype=np.float32)
        joints_3d = joints_3d[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()
        valid = np.asarray(record.get("right_hand_joint_valid", np.ones((21, 1))), dtype=np.float32).reshape(-1)
        valid = valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
        cam = record["camera_param"]
        fx, fy = cam["focal"]
        cx, cy = cam["princpt"]
        intrinsics = [float(fx), float(fy), float(cx), float(cy)]
        valid_mask = _as_valid_mask(joints_3d, fallback=valid > 0.5)
        return sample["image_path"], joints_3d, intrinsics, valid_mask

    def __getitem__(self, idx):
        sample = self.samples[idx]
        if self.dataset == "ho3d":
            image_path, joints_3d, intrinsics, valid_mask = self._load_ho3d_item(sample)
        else:
            image_path, joints_3d, intrinsics, valid_mask = self._load_interhand_item(sample)

        image = cv2.imread(os.fspath(image_path))
        if image is None:
            return self.__getitem__((idx + 1) % len(self.samples))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image, K, scale, pad_left, pad_top = resize_pad_image(image, intrinsics, self.target_size)
        joints_2d = project_points(joints_3d, intrinsics)
        joints_2d[:, 0] = joints_2d[:, 0] * scale + pad_left
        joints_2d[:, 1] = joints_2d[:, 1] * scale + pad_top
        joints_3d = np.nan_to_num(joints_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        return {
            "img": normalize_image(image),
            "joints_3d": torch.from_numpy(joints_3d).float(),
            "joints_2d": torch.from_numpy(joints_2d).float(),
            "valid_mask": torch.from_numpy(valid_mask).bool(),
            "K": torch.from_numpy(K).float(),
            "img_path": os.fspath(image_path),
        }
