import json
import pickle
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...cmr.datasets.DexYCB.dexycb_single_frame import (
    color_jitter,
    cutout,
    normalize_image,
    resize_pad_image,
)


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
        return 10**12


def augment_image(image):
    if np.random.rand() < 0.8:
        image = color_jitter(image)
    if np.random.rand() < 0.3:
        ksize = random_choice([3, 5, 7])
        sigma = float(np.random.uniform(0.5, 1.5))
        image = cv2.GaussianBlur(image, (ksize, ksize), sigma)
    if np.random.rand() < 0.5:
        noise_std = float(np.random.uniform(0.01, 0.05)) * 255.0
        noise = np.random.randn(*image.shape).astype(np.float32) * noise_std
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if np.random.rand() < 0.5:
        image = cutout(image, max_h=60, max_w=60, n_holes=int(np.random.randint(1, 3)))
    return image


def random_choice(values):
    return values[int(np.random.randint(0, len(values)))]


class HO3DTinySingleFrameDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split="train",
        train=True,
        max_samples=None,
        target_size=(224, 224),
        seed=42,
        do_augmentation=True,
        z_sign=-1.0,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.train = train
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.seed = seed
        self.do_augmentation = do_augmentation and train
        self.z_sign = float(z_sign)
        self.samples = self._build_samples()
        if self.max_samples:
            self.samples = self.samples[:int(self.max_samples)]
        print(f"HO3D tiny {split} single frames: {len(self.samples)}")

    def _build_samples(self):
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
                    samples.append((img_path, meta_path))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, meta_path = self.samples[idx]
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                raise ValueError(f"failed to read image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            joints = np.asarray(meta["handJoints3D"], dtype=np.float32)[HO3D_TO_MODEL_JOINT_ORDER].copy()
            joints[:, 2] *= self.z_sign
            joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            cam = np.asarray(meta["camMat"], dtype=np.float32)
            intrinsics = (float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2]))
            valid_mask = (joints[:, 2] > 0) & ~np.isnan(joints).any(axis=1) & ~np.isinf(joints).any(axis=1)

            image, K = resize_pad_image(image, intrinsics, self.target_size)
            if self.do_augmentation:
                image = augment_image(image)
            image = normalize_image(image)
            return {
                "img": image,
                "joints_3d": torch.from_numpy(joints).float(),
                "valid_mask": torch.from_numpy(valid_mask).bool(),
                "K": torch.from_numpy(K).float(),
                "img_path": str(img_path),
            }
        except Exception as e:
            print(f"warning: failed to load HO3D frame {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.samples))


class InterHandTinySingleFrameDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split="train",
        train=True,
        max_samples=None,
        target_size=(224, 224),
        seed=42,
        do_augmentation=True,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.train = train
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.seed = seed
        self.do_augmentation = do_augmentation and train
        self.image_root = self.root_dir / "InterHand2.6M_5fps_batch1" / "images" / split
        self.samples = self._load_samples()
        if self.max_samples:
            self.samples = self.samples[:int(self.max_samples)]
        print(f"InterHand tiny {split} single frames: {len(self.samples)}")

    def _load_samples(self):
        combined_path = self.root_dir / self.split / f"InterHand2.6M_{self.split}_right_hand_16k_combined.json"
        with open(combined_path, encoding="utf-8") as f:
            records = json.load(f)
        for rec in records:
            rec["file_name"] = rec["file_name"].replace("\\", "/")
            rec["folder"] = str(PurePosixPath(rec["file_name"]).parent)
            rec["frame_idx"] = int(rec["frame_idx"])
        records.sort(key=lambda r: (r["folder"], r["frame_idx"], r["file_name"]))
        return [rec for rec in records if (self.image_root / rec["file_name"]).exists()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        img_path = self.image_root / rec["file_name"]
        try:
            image = cv2.imread(str(img_path))
            if image is None:
                raise ValueError(f"failed to read image: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            joints = np.asarray(rec["right_hand_joints_camera_m"], dtype=np.float32)
            joints = joints[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()
            joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            joint_valid = np.asarray(rec.get("right_hand_joint_valid", [[1.0]] * 21), dtype=np.float32).reshape(-1)
            joint_valid = joint_valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
            valid_mask = (joint_valid > 0.5) & (joints[:, 2] > 0) & ~np.isnan(joints).any(axis=1) & ~np.isinf(joints).any(axis=1)

            cam = rec["camera_param"]
            fx, fy = cam["focal"]
            cx, cy = cam["princpt"]
            image, K = resize_pad_image(image, (float(fx), float(fy), float(cx), float(cy)), self.target_size)
            if self.do_augmentation:
                image = augment_image(image)
            image = normalize_image(image)
            return {
                "img": image,
                "joints_3d": torch.from_numpy(joints).float(),
                "valid_mask": torch.from_numpy(valid_mask).bool(),
                "K": torch.from_numpy(K).float(),
                "img_path": str(img_path),
            }
        except Exception as e:
            print(f"warning: failed to load InterHand frame {img_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.samples))
