import json
import os
import pickle
import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from skimage.filters import gaussian
from torch.utils.data import Dataset

from hamer.compare.single_frame_dataset import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    apply_augmentation,
    make_augment_params,
)
from hamer.datasets.utils import convert_cvimg_to_tensor, generate_image_patch_cv2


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


def numeric_key(path):
    try:
        return int(path.stem)
    except ValueError:
        digits = "".join(ch for ch in path.stem if ch.isdigit())
        return int(digits) if digits else 10**12


def project_points(keypoints_3d, intrinsics):
    fx, fy, cx, cy = intrinsics
    z = np.clip(keypoints_3d[:, 2], 1e-6, None)
    u = fx * keypoints_3d[:, 0] / z + cx
    v = fy * keypoints_3d[:, 1] / z + cy
    return np.stack([u, v], axis=1).astype(np.float32)


def bbox_from_keypoints(points_2d, valid, width, height):
    visible = points_2d[valid]
    if len(visible) < 2:
        return np.array([width * 0.5, height * 0.5], dtype=np.float32), float(max(width, height))
    x1, y1 = visible.min(axis=0)
    x2, y2 = visible.max(axis=0)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    size = float(max(x2 - x1, y2 - y1, 1.0))
    return center, size


class TinyHandSingleFrameDataset(Dataset):
    """Single-frame HO3D/InterHand tiny dataset for HaMeR fine-tuning."""

    def __init__(
        self,
        dataset,
        root_dir,
        split="train",
        train=True,
        max_samples=None,
        target_size=(256, 256),
        target_focal=1000.0,
        bbox_rescale_factor=2.0,
        z_sign=-1.0,
        seed=42,
    ):
        self.dataset = str(dataset).lower()
        self.root_dir = Path(root_dir)
        self.split = split
        self.train = train
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.target_focal = float(target_focal)
        self.bbox_rescale_factor = float(bbox_rescale_factor)
        self.z_sign = float(z_sign)
        self.seed = int(seed)

        if self.dataset == "ho3d":
            self.samples = self._load_ho3d_samples()
        elif self.dataset in {"interhand", "interhand2m", "interhand2.6m"}:
            self.samples = self._load_interhand_samples()
        else:
            raise ValueError(f"Unsupported tiny dataset: {dataset}")

        if self.max_samples is not None:
            self.samples = self.samples[: int(self.max_samples)]
        print(f"{self.dataset} {self.split} single frames: {len(self.samples)}")

    def _load_ho3d_samples(self):
        split_root = self.root_dir / self.split
        samples = []
        for seq_dir in sorted([p for p in split_root.iterdir() if p.is_dir()], key=lambda p: p.name):
            rgb_dir = seq_dir / "rgb"
            meta_dir = seq_dir / "meta"
            if not rgb_dir.exists() or not meta_dir.exists():
                continue
            for img_path in sorted(rgb_dir.glob("*.jpg"), key=numeric_key):
                meta_path = meta_dir / f"{img_path.stem}.pkl"
                if meta_path.exists():
                    samples.append({"image_path": img_path, "meta_path": meta_path})
        return samples

    def _load_interhand_samples(self):
        image_root = self.root_dir / "InterHand2.6M_5fps_batch1" / "images" / self.split
        prefix = "InterHand2.6M_train" if self.split == "train" else "InterHand2.6M_evaluation"
        combined_path = self.root_dir / self.split / f"{prefix}_right_hand_16k_combined.json"
        with open(combined_path, encoding="utf-8") as f:
            records = json.load(f)

        samples = []
        for rec in records:
            rec["file_name"] = rec["file_name"].replace("\\", "/")
            rec["folder"] = str(PurePosixPath(rec["file_name"]).parent)
            rec["frame_idx"] = int(rec["frame_idx"])
            image_path = image_root / rec["file_name"]
            if image_path.exists():
                samples.append({"image_path": image_path, "record": rec})
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_ho3d_item(self, sample):
        with open(sample["meta_path"], "rb") as f:
            meta = pickle.load(f)
        keypoints_3d = np.asarray(meta["handJoints3D"], dtype=np.float32)
        if keypoints_3d.shape != (21, 3):
            raise ValueError(f"HO3D handJoints3D shape must be (21, 3), got {keypoints_3d.shape}: {sample['meta_path']}")
        keypoints_3d = keypoints_3d[HO3D_TO_MODEL_JOINT_ORDER].copy()
        keypoints_3d[:, 2] *= self.z_sign
        cam = np.asarray(meta["camMat"], dtype=np.float32)
        intrinsics = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
        valid_mask = (keypoints_3d[:, 2] > 0) & ~np.isnan(keypoints_3d).any(axis=1) & ~np.isinf(keypoints_3d).any(axis=1)
        return sample["image_path"], keypoints_3d, intrinsics, valid_mask

    def _load_interhand_item(self, sample):
        rec = sample["record"]
        keypoints_3d = np.asarray(rec["right_hand_joints_camera_m"], dtype=np.float32)
        if keypoints_3d.shape != (21, 3):
            raise ValueError(f"InterHand right_hand_joints_camera_m shape must be (21, 3), got {keypoints_3d.shape}")
        keypoints_3d = keypoints_3d[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()

        joint_valid = np.asarray(rec.get("right_hand_joint_valid", [[1.0]] * 21), dtype=np.float32).reshape(-1)
        joint_valid = joint_valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
        valid_mask = (
            (joint_valid > 0.5)
            & (keypoints_3d[:, 2] > 0)
            & ~np.isnan(keypoints_3d).any(axis=1)
            & ~np.isinf(keypoints_3d).any(axis=1)
        )

        cam = rec["camera_param"]
        fx, fy = cam["focal"]
        cx, cy = cam["princpt"]
        intrinsics = [float(fx), float(fy), float(cx), float(cy)]
        return sample["image_path"], keypoints_3d, intrinsics, valid_mask

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            if self.dataset == "ho3d":
                img_path, keypoints_3d, intrinsics, valid_mask = self._load_ho3d_item(sample)
            else:
                img_path, keypoints_3d, intrinsics, valid_mask = self._load_interhand_item(sample)

            image_bgr = cv2.imread(os.fspath(img_path))
            if image_bgr is None:
                raise ValueError(f"failed to read image: {img_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_h, image_w = image_rgb.shape[:2]

            keypoints_2d = project_points(keypoints_3d, intrinsics)
            center, bbox_size = bbox_from_keypoints(keypoints_2d, valid_mask, image_w, image_h)
            bbox_size = bbox_size * self.bbox_rescale_factor

            aug_params = make_augment_params() if self.train else None
            image_aug = apply_augmentation(image_rgb, aug_params)
            downsampling_factor = bbox_size / float(self.target_size[0])
            if downsampling_factor > 1.1:
                image_aug = gaussian(
                    image_aug,
                    sigma=(downsampling_factor - 1.0) / 2.0,
                    channel_axis=2,
                    preserve_range=True,
                ).astype(np.uint8)

            img_patch, _ = generate_image_patch_cv2(
                image_aug[:, :, ::-1],
                center[0],
                center[1],
                bbox_size,
                bbox_size,
                self.target_size[1],
                self.target_size[0],
                False,
                1.0,
                0,
                border_mode=cv2.BORDER_CONSTANT,
            )
            img_patch = img_patch[:, :, ::-1]
            img_tensor = convert_cvimg_to_tensor(img_patch)
            for c in range(3):
                img_tensor[c] = (img_tensor[c] - DEFAULT_MEAN[c]) / DEFAULT_STD[c]

            return {
                "img": img_tensor.astype(np.float32),
                "keypoints_3d": torch.from_numpy(keypoints_3d).float(),
                "keypoints_2d": torch.from_numpy(keypoints_2d).float(),
                "valid_mask": torch.from_numpy(valid_mask).bool(),
                "intrinsics": torch.tensor(intrinsics, dtype=torch.float32),
                "box_center": torch.from_numpy(center).float(),
                "box_size": torch.tensor(bbox_size, dtype=torch.float32),
                "img_size": torch.tensor([image_w, image_h], dtype=torch.float32),
                "right": torch.tensor(1.0, dtype=torch.float32),
                "img_path": os.fspath(img_path),
                "label_path": os.fspath(sample.get("meta_path", "")),
                "frame_id": torch.tensor(idx, dtype=torch.long),
            }
        except Exception as exc:
            print(f"warning: failed to load tiny sample {idx}: {exc}")
            return self.__getitem__((idx + 1) % len(self.samples))
