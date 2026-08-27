import glob
import os
import random

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset


def color_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    image = image.astype(np.float32) / 255.0
    image = image + random.uniform(-brightness, brightness)

    alpha_c = random.uniform(1.0 - contrast, 1.0 + contrast)
    gray = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2GRAY)
    image = image * alpha_c + (1.0 - alpha_c) * gray[:, :, None]

    alpha_s = random.uniform(1.0 - saturation, 1.0 + saturation)
    gray = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2GRAY)
    image = image * alpha_s + (1.0 - alpha_s) * gray[:, :, None]

    hsv = cv2.cvtColor(np.clip(image, 0, 1), cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-hue, hue) * 179) % 180
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(image * 255, 0, 255).astype(np.uint8)


def cutout(image, max_h=60, max_w=60, n_holes=1):
    h, w = image.shape[:2]
    out = image.copy()
    for _ in range(n_holes):
        hole_h = random.randint(10, min(max_h, h))
        hole_w = random.randint(10, min(max_w, w))
        y = random.randint(0, max(0, h - hole_h))
        x = random.randint(0, max(0, w - hole_w))
        out[y:y + hole_h, x:x + hole_w] = 0
    return out


def resize_pad_image(image, intrinsics, target_size):
    target_h, target_w = tuple(target_size)
    h, w = image.shape[:2]
    fx, fy, cx, cy = intrinsics

    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_right = target_w - new_w - pad_left
    image = cv2.copyMakeBorder(
        image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=[0, 0, 0],
    )

    K = np.array(
        [
            [fx * scale, 0.0, cx * scale + pad_left],
            [0.0, fy * scale, cy * scale + pad_top],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return image, K, scale, pad_left, pad_top


def normalize_image(image):
    image = image.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    image = (image - mean) / std
    return torch.from_numpy(image).permute(2, 0, 1).float()


class DexYCBSingleFrameDataset(Dataset):
    """DexYCB single-frame dataset using the same random split policy as the sequence dataset."""

    def __init__(
        self,
        root_dir,
        intrinsics_dir,
        camera_name_to_sn=None,
        train=True,
        val_split=0.1,
        max_samples=None,
        target_size=(256, 256),
        seed=42,
        do_augmentation=True,
        color_jitter_prob=0.8,
        blur_prob=0.3,
        noise_prob=0.5,
        cutout_prob=0.5,
    ):
        self.root_dir = root_dir
        self.intrinsics_dir = intrinsics_dir
        self.camera_name_to_sn = camera_name_to_sn or {}
        self.train = train
        self.val_split = val_split
        self.max_samples = max_samples
        self.target_size = tuple(target_size)
        self.seed = seed
        self.do_augmentation = do_augmentation and train
        self.color_jitter_prob = color_jitter_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.cutout_prob = cutout_prob

        self.intrinsics = self._load_intrinsics()
        self.samples = self._build_and_split_samples()
        if self.max_samples and len(self.samples) > self.max_samples:
            rng = random.Random(self.seed + (0 if train else 1))
            self.samples = rng.sample(self.samples, self.max_samples)
        print(f"{'Train' if train else 'Val'} frames: {len(self.samples)}")

    def _load_intrinsics(self):
        intrinsics = {}
        yml_files = glob.glob(os.path.join(self.intrinsics_dir, "*.yml"))
        if not yml_files:
            raise RuntimeError(f"No intrinsics files found in {self.intrinsics_dir}")
        for fp in yml_files:
            sn = os.path.basename(fp).split("_")[0]
            with open(fp, encoding="utf-8") as f:
                data = yaml.load(f, Loader=yaml.FullLoader)
            color = data["color"]
            intrinsics[sn] = (color["fx"], color["fy"], color["ppx"], color["ppy"])
        return intrinsics

    def _build_and_split_samples(self):
        label_files = glob.glob(os.path.join(self.root_dir, "**", "labels_*.npz"), recursive=True)
        samples = []
        for label_path in label_files:
            folder = os.path.dirname(label_path)
            cam_name = os.path.basename(folder)
            sn = self.camera_name_to_sn.get(cam_name, cam_name)
            if sn not in self.intrinsics:
                continue
            fid = int(os.path.basename(label_path).split("_")[1].split(".")[0])
            img_path = os.path.join(folder, f"color_{fid:06d}.jpg")
            if os.path.exists(img_path):
                samples.append((cam_name, img_path, label_path, fid))

        samples.sort(key=lambda x: (x[0], x[3], x[1]))
        rng = random.Random(self.seed)
        rng.shuffle(samples)
        split_idx = int(len(samples) * (1.0 - self.val_split))
        return samples[:split_idx] if self.train else samples[split_idx:]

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

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cam_name, img_path, label_path, _ = self.samples[idx]
        sn = self.camera_name_to_sn.get(cam_name, cam_name)
        fx, fy, cx, cy = self.intrinsics[sn]

        image = cv2.imread(img_path)
        if image is None:
            return self.__getitem__((idx + 1) % len(self.samples))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = np.load(label_path)
        joints_3d = label["joint_3d"]
        if joints_3d.ndim == 3:
            joints_3d = joints_3d.squeeze(0)
        joints_3d = joints_3d.astype(np.float32)

        joints_2d = label["joint_2d"] if "joint_2d" in label.files else None
        if joints_2d is not None and joints_2d.ndim == 3:
            joints_2d = joints_2d.squeeze(0)

        valid_mask = (joints_3d[:, 2] > 0) & ~np.isnan(joints_3d).any(axis=1) & ~np.isinf(joints_3d).any(axis=1)
        joints_3d = np.nan_to_num(joints_3d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        image, K, scale, pad_left, pad_top = resize_pad_image(image, (fx, fy, cx, cy), self.target_size)
        if joints_2d is not None:
            joints_2d = joints_2d.astype(np.float32)
            joints_2d[:, 0] = joints_2d[:, 0] * scale + pad_left
            joints_2d[:, 1] = joints_2d[:, 1] * scale + pad_top
        else:
            z = np.clip(joints_3d[:, 2], 1e-6, None)
            joints_2d = np.stack(
                [K[0, 0] * joints_3d[:, 0] / z + K[0, 2], K[1, 1] * joints_3d[:, 1] / z + K[1, 2]],
                axis=1,
            ).astype(np.float32)

        if self.do_augmentation:
            image = self._augment(image)
        image = normalize_image(image)

        return {
            "img": image,
            "joints_3d": torch.from_numpy(joints_3d).float(),
            "joints_2d": torch.from_numpy(joints_2d).float(),
            "valid_mask": torch.from_numpy(valid_mask).bool(),
            "K": torch.from_numpy(K).float(),
            "img_path": img_path,
        }
