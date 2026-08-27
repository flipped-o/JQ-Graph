import glob
import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from skimage.filters import gaussian
from torch.utils.data import Dataset

from hamer.datasets.utils import convert_cvimg_to_tensor, generate_image_patch_cv2


DEFAULT_MEAN = 255.0 * np.array([0.485, 0.456, 0.406], dtype=np.float32)
DEFAULT_STD = 255.0 * np.array([0.229, 0.224, 0.225], dtype=np.float32)


def color_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    image = image.astype(np.float32) / 255.0
    image = image + random.uniform(-brightness, brightness)

    alpha_c = random.uniform(1 - contrast, 1 + contrast)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = image * alpha_c + (1 - alpha_c) * gray[:, :, None]

    alpha_s = random.uniform(1 - saturation, 1 + saturation)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = image * alpha_s + (1 - alpha_s) * gray[:, :, None]

    hsv = cv2.cvtColor(np.clip(image, 0.0, 1.0), cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-hue, hue) * 179) % 180
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(image * 255, 0, 255).astype(np.uint8)


def cutout(image, max_h=60, max_w=60, n_holes=1):
    h, w = image.shape[:2]
    out = image.copy()
    for _ in range(n_holes):
        hole_h = random.randint(10, max_h)
        hole_w = random.randint(10, max_w)
        y = random.randint(0, max(0, h - hole_h))
        x = random.randint(0, max(0, w - hole_w))
        out[y:y + hole_h, x:x + hole_w] = 0
    return out


def make_augment_params():
    return {
        "do_color_jitter": random.random() < 0.8,
        "do_blur": random.random() < 0.3,
        "do_noise": random.random() < 0.5,
        "do_cutout": random.random() < 0.5,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.05,
        "blur_ksize": random.choice([3, 5, 7]),
        "blur_sigma": random.uniform(0.5, 1.5),
        "noise_std": random.uniform(0.01, 0.05),
        "cutout_max_h": 60,
        "cutout_max_w": 60,
        "cutout_n_holes": random.randint(1, 2),
    }


def apply_augmentation(image, params):
    if params is None:
        return image
    out = image
    if params["do_color_jitter"]:
        out = color_jitter(
            out,
            brightness=params["brightness"],
            contrast=params["contrast"],
            saturation=params["saturation"],
            hue=params["hue"],
        )
    if params["do_blur"]:
        out = cv2.GaussianBlur(out, (params["blur_ksize"], params["blur_ksize"]), params["blur_sigma"])
    if params["do_noise"]:
        noise = np.random.randn(*out.shape).astype(np.float32) * params["noise_std"] * 255.0
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if params["do_cutout"]:
        out = cutout(
            out,
            max_h=params["cutout_max_h"],
            max_w=params["cutout_max_w"],
            n_holes=params["cutout_n_holes"],
        )
    return out


class DexYCBSingleFrameDataset(Dataset):
    """DexYCB single-frame dataset with the same random split style as the sequence dataset."""

    def __init__(
        self,
        root_dir: str,
        intrinsics_dir: str,
        camera_name_to_sn: Optional[Dict[str, str]] = None,
        train: bool = True,
        val_split: float = 0.1,
        max_samples: Optional[int] = None,
        target_size: Tuple[int, int] = (256, 256),
        target_focal: float = 1000.0,
        bbox_rescale_factor: float = 2.0,
        seed: int = 42,
    ):
        self.root_dir = root_dir
        self.intrinsics_dir = intrinsics_dir
        self.camera_name_to_sn = camera_name_to_sn or {}
        self.train = train
        self.val_split = val_split
        self.max_samples = max_samples
        self.target_size = target_size
        self.target_focal = target_focal
        self.bbox_rescale_factor = bbox_rescale_factor
        self.seed = seed

        self.intrinsics = self._load_intrinsics()
        self.samples = self._build_and_split_samples()
        if self.max_samples and len(self.samples) > self.max_samples:
            rng = random.Random(self.seed + (0 if self.train else 1))
            self.samples = rng.sample(self.samples, self.max_samples)
        print(f"{'Train' if train else 'Val'} single frames: {len(self.samples)}")

    def _load_intrinsics(self):
        intrinsics = {}
        yml_files = glob.glob(os.path.join(self.intrinsics_dir, "*.yml"))
        if not yml_files:
            raise RuntimeError(f"No intrinsics files found in {self.intrinsics_dir}")
        for path in yml_files:
            basename = os.path.basename(path)
            sn = basename.split("_")[0]
            with open(path, encoding="utf-8") as f:
                data = yaml.load(f, Loader=yaml.FullLoader)
            color = data["color"]
            intrinsics[sn] = (float(color["fx"]), float(color["fy"]), float(color["ppx"]), float(color["ppy"]))
        return intrinsics

    def _build_and_split_samples(self):
        label_files = glob.glob(os.path.join(self.root_dir, "**", "labels_*.npz"), recursive=True)
        samples: List[Tuple[str, str, str, int]] = []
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

        rng = random.Random(self.seed)
        rng.shuffle(samples)
        split_idx = int(len(samples) * (1.0 - self.val_split))
        return samples[:split_idx] if self.train else samples[split_idx:]

    @staticmethod
    def _load_keypoints(label_path):
        data = np.load(label_path)
        keypoints = data["joint_3d"].astype(np.float32)
        if keypoints.ndim == 3:
            keypoints = keypoints.squeeze(0)
        return keypoints

    @staticmethod
    def _project_points(keypoints_3d, intrinsics):
        fx, fy, cx, cy = intrinsics
        z = np.clip(keypoints_3d[:, 2], 1e-6, None)
        u = fx * keypoints_3d[:, 0] / z + cx
        v = fy * keypoints_3d[:, 1] / z + cy
        return np.stack([u, v], axis=1).astype(np.float32)

    @staticmethod
    def _bbox_from_keypoints(points_2d, valid, width, height):
        visible = points_2d[valid]
        if len(visible) < 2:
            return np.array([width * 0.5, height * 0.5], dtype=np.float32), float(max(width, height))
        x1, y1 = visible.min(axis=0)
        x2, y2 = visible.max(axis=0)
        center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
        size = float(max(x2 - x1, y2 - y1, 1.0))
        return center, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cam_name, img_path, label_path, fid = self.samples[idx]
        sn = self.camera_name_to_sn.get(cam_name, cam_name)
        intrinsics = self.intrinsics[sn]

        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            return self.__getitem__((idx + 1) % len(self.samples))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_h, image_w = image_rgb.shape[:2]

        keypoints_3d = self._load_keypoints(label_path)
        valid_mask = (keypoints_3d[:, 2] > 0) & ~np.isnan(keypoints_3d).any(axis=1) & ~np.isinf(keypoints_3d).any(axis=1)
        keypoints_2d = self._project_points(keypoints_3d, intrinsics)
        center, bbox_size = self._bbox_from_keypoints(keypoints_2d, valid_mask, image_w, image_h)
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
            "img_path": img_path,
            "label_path": label_path,
            "frame_id": torch.tensor(fid, dtype=torch.long),
        }
