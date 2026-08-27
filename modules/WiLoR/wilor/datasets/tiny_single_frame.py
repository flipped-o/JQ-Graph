import json
import os
import pickle
import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...wilor.datasets.dexycb_single_frame import color_jitter, cutout, normalize_image, resize_pad_image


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


def project_points(points_3d, intrinsics):
    fx, fy, cx, cy = intrinsics
    z = np.clip(points_3d[:, 2], 1e-6, None)
    u = fx * points_3d[:, 0] / z + cx
    v = fy * points_3d[:, 1] / z + cy
    return np.stack([u, v], axis=1).astype(np.float32)


def valid_mask_from_joints(joints_3d, fallback=None):
    valid = (joints_3d[:, 2] > 0) & ~np.isnan(joints_3d).any(axis=1) & ~np.isinf(joints_3d).any(axis=1)
    if fallback is not None:
        valid = valid & np.asarray(fallback, dtype=bool).reshape(-1)
    return valid


class TinyHandSingleFrameDataset(Dataset):
    """Single-frame HO3D/InterHand tiny dataset for WiLoR fine-tuning."""

    def __init__(
        self,
        dataset,
        root_dir,
        split="train",
        train=True,
        max_samples=2000,
        target_size=(256, 256),
        do_augmentation=True,
        z_sign=-1.0,
        seed=42,
        color_jitter_prob=0.8,
        blur_prob=0.3,
        noise_prob=0.5,
        cutout_prob=0.5,
    ):
        self.dataset = str(dataset).lower()
        self.root_dir = Path(root_dir)
        self.split = split
        self.train = bool(train)
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.do_augmentation = bool(do_augmentation) and self.train
        self.z_sign = float(z_sign)
        self.seed = int(seed)
        self.color_jitter_prob = color_jitter_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.cutout_prob = cutout_prob

        if self.dataset == "ho3d":
            self.samples = self._load_ho3d_samples()
        elif self.dataset in {"interhand", "interhand2m", "interhand2.6m"}:
            self.samples = self._load_interhand_samples()
        else:
            raise ValueError(f"Unsupported tiny dataset: {dataset}")

        if self.max_samples is not None:
            self.samples = self.samples[: int(self.max_samples)]
        print(f"{self.dataset} {self.split} frames: {len(self.samples)}")

    def _load_ho3d_samples(self):
        split_root = self.root_dir / self.split
        selected = self.root_dir / f"selected_{self.split}_frames.txt"
        rel_files = []
        if selected.exists():
            rel_files = [
                line.strip().replace("\\", "/")
                for line in selected.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            for seq_dir in sorted([p for p in split_root.iterdir() if p.is_dir()], key=lambda p: p.name):
                rgb_dir = seq_dir / "rgb"
                if not rgb_dir.exists():
                    continue
                for image_path in sorted(rgb_dir.glob("*.jpg"), key=numeric_key):
                    rel_files.append(str(PurePosixPath(seq_dir.name) / "rgb" / image_path.name))

        samples = []
        for rel in rel_files:
            image_path = split_root / Path(rel)
            meta_path = image_path.parent.parent / "meta" / f"{image_path.stem}.pkl"
            if image_path.exists() and meta_path.exists():
                samples.append({"image_path": image_path, "meta_path": meta_path})
        return samples

    def _load_interhand_samples(self):
        image_root = self.root_dir / "InterHand2.6M_5fps_batch1" / "images" / self.split
        prefix = "InterHand2.6M_train" if self.split == "train" else "InterHand2.6M_evaluation"
        combined_path = self.root_dir / self.split / f"{prefix}_right_hand_16k_combined.json"
        if not combined_path.exists():
            raise FileNotFoundError(combined_path)

        with open(combined_path, encoding="utf-8") as f:
            records = json.load(f)

        samples = []
        for record in records:
            file_name = record["file_name"].replace("\\", "/")
            image_path = image_root / Path(PurePosixPath(file_name))
            if image_path.exists():
                samples.append({"image_path": image_path, "record": record})
        return samples

    def __len__(self):
        return len(self.samples)

    def _augment(self, image):
        if random.random() < self.color_jitter_prob:
            image = color_jitter(image)
        if random.random() < self.blur_prob:
            ksize = random.choice([3, 5, 7])
            image = cv2.GaussianBlur(image, (ksize, ksize), random.uniform(0.5, 1.5))
        if random.random() < self.noise_prob:
            noise = np.random.randn(*image.shape).astype(np.float32) * random.uniform(0.01, 0.05) * 255.0
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if random.random() < self.cutout_prob:
            image = cutout(image, n_holes=random.randint(1, 2))
        return image

    def _load_ho3d_item(self, sample):
        with open(sample["meta_path"], "rb") as f:
            meta = pickle.load(f)
        joints_3d = np.asarray(meta["handJoints3D"], dtype=np.float32)
        if joints_3d.shape == (3, 21):
            joints_3d = joints_3d.T.copy()
        if joints_3d.shape != (21, 3):
            raise ValueError(f"HO3D handJoints3D shape must be (21, 3), got {joints_3d.shape}: {sample['meta_path']}")

        joints_3d = joints_3d[HO3D_TO_MODEL_JOINT_ORDER].copy()
        joints_3d[:, 2] *= self.z_sign
        cam = np.asarray(meta["camMat"], dtype=np.float32)
        intrinsics = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
        valid_mask = valid_mask_from_joints(joints_3d)
        return sample["image_path"], joints_3d, intrinsics, valid_mask

    def _load_interhand_item(self, sample):
        record = sample["record"]
        joints_3d = np.asarray(record["right_hand_joints_camera_m"], dtype=np.float32)
        if joints_3d.shape != (21, 3):
            raise ValueError(f"InterHand right_hand_joints_camera_m shape must be (21, 3), got {joints_3d.shape}")

        joints_3d = joints_3d[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()
        joint_valid = np.asarray(record.get("right_hand_joint_valid", [[1.0]] * 21), dtype=np.float32).reshape(-1)
        joint_valid = joint_valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
        valid_mask = valid_mask_from_joints(joints_3d, fallback=joint_valid > 0.5)

        cam = record["camera_param"]
        fx, fy = cam["focal"]
        cx, cy = cam["princpt"]
        intrinsics = [float(fx), float(fy), float(cx), float(cy)]
        return sample["image_path"], joints_3d, intrinsics, valid_mask

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            if self.dataset == "ho3d":
                image_path, joints_3d, intrinsics, valid_mask = self._load_ho3d_item(sample)
            else:
                image_path, joints_3d, intrinsics, valid_mask = self._load_interhand_item(sample)

            image = cv2.imread(os.fspath(image_path))
            if image is None:
                raise ValueError(f"failed to read image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            image, K, scale, pad_left, pad_top = resize_pad_image(image, intrinsics, self.target_size)
            joints_2d = project_points(joints_3d, intrinsics)
            joints_2d[:, 0] = joints_2d[:, 0] * scale + pad_left
            joints_2d[:, 1] = joints_2d[:, 1] * scale + pad_top
            joints_3d = np.nan_to_num(joints_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            if self.do_augmentation:
                image = self._augment(image)

            return {
                "img": normalize_image(image),
                "joints_3d": torch.from_numpy(joints_3d).float(),
                "joints_2d": torch.from_numpy(joints_2d).float(),
                "valid_mask": torch.from_numpy(valid_mask).bool(),
                "K": torch.from_numpy(K).float(),
                "img_path": os.fspath(image_path),
            }
        except Exception as exc:
            print(f"warning: failed to load tiny sample {idx}: {exc}")
            return self.__getitem__((idx + 1) % len(self.samples))
