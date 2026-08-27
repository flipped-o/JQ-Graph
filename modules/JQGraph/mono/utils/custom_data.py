import os
import glob
import random
import yaml
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from .canonical_transform import canonical_transform
from .comparison_utils import (
    apply_image_augment,
    bbox_from_keypoints,
    make_image_augment_params,
    make_intrinsics_matrix,
    project_points,
)


class DexYCBFixedSplitDataset(Dataset):
    """
    DexYCB fixed-split dataset.

    Behavior:
    1. Scan all samples under root_dir.
    2. If split_file is provided, keep only samples matched by the whitelist.
    3. If split_file is not provided, fall back to val_split random split.
    """

    def __init__(
        self,
        root_dir,
        intrinsics_dir,
        camera_name_to_sn=None,
        split_file=None,
        sequence_length=8,
        frame_interval=2,
        train=True,
        val_split=0.0,
        max_samples=None,
        target_size=(518, 518),
        target_focal=1000.0,
        seed=42,
        single_frame=False,
        return_raw=False,
    ):
        self.root_dir = root_dir
        self.intrinsics_dir = intrinsics_dir
        self.camera_name_to_sn = camera_name_to_sn or {}
        self.split_file = split_file

        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.target_size = target_size
        self.target_focal = target_focal

        self.train = train
        self.val_split = val_split
        self.max_samples = max_samples
        self.seed = seed
        self.single_frame = single_frame
        self.return_raw = return_raw

        random.seed(self.seed)
        np.random.seed(self.seed)

        self.intrinsics = self._load_intrinsics()
        self.sequences = self._build_sequences()

        if self.max_samples and len(self.sequences) > self.max_samples:
            self.sequences = random.sample(self.sequences, self.max_samples)

        print(f"{'Train' if train else 'Val'} sequences: {len(self.sequences)}")

    def _load_intrinsics(self):
        intrinsics = {}
        yml_files = glob.glob(os.path.join(self.intrinsics_dir, "*.yml"))
        if not yml_files:
            raise RuntimeError(f"无内参文件: {self.intrinsics_dir}")

        for f in yml_files:
            basename = os.path.basename(f)
            sn = basename.split('_')[0]
            with open(f, encoding='utf-8') as file:
                data = yaml.load(file, Loader=yaml.FullLoader)
            color = data['color']
            intrinsics[sn] = (color['fx'], color['fy'], color['ppx'], color['ppy'])
        return intrinsics

    def _normalize_path(self, path):
        return os.path.normpath(str(path)).replace('\\', '/')

    def _load_split_keys(self):
        if not self.split_file:
            return None
        if not os.path.isfile(self.split_file):
            raise FileNotFoundError(f"固定 split 文件不存在: {self.split_file}")

        keys = set()
        with open(self.split_file, encoding='utf-8') as f:
            for raw in f:
                item = raw.strip()
                if not item or item.startswith('#'):
                    continue
                item = item.replace('\\', '/')
                keys.add(item)
                keys.add(self._normalize_path(item))
                keys.add(os.path.basename(item))
        return keys

    def _sequence_keys(self, folder, seq):
        keys = {self._normalize_path(folder), os.path.basename(folder)}
        root_norm = self._normalize_path(self.root_dir)
        folder_norm = self._normalize_path(folder)
        if folder_norm.startswith(root_norm.rstrip('/') + '/'):
            keys.add(folder_norm[len(root_norm.rstrip('/') + '/') :])

        for _, img_path, lab_path, _ in seq:
            for path in (img_path, lab_path):
                norm_path = self._normalize_path(path)
                keys.add(norm_path)
                keys.add(os.path.basename(path))
                if norm_path.startswith(root_norm.rstrip('/') + '/'):
                    keys.add(norm_path[len(root_norm.rstrip('/') + '/') :])
        return keys

    def _build_sequences(self):
        label_files = glob.glob(os.path.join(self.root_dir, "**", "labels_*.npz"), recursive=True)
        folder_to_frames = {}

        for label_path in label_files:
            folder = os.path.dirname(label_path)
            cam_name = os.path.basename(folder)
            fid = int(os.path.basename(label_path).split("_")[1].split(".")[0])
            img_path = os.path.join(folder, f"color_{fid:06d}.jpg")
            if os.path.exists(img_path):
                folder_to_frames.setdefault(folder, []).append((cam_name, img_path, label_path, fid))

        all_seqs = []
        step = self.sequence_length if self.train else self.frame_interval

        for folder, frames in folder_to_frames.items():
            if len(frames) < self.sequence_length:
                continue

            cam_name = frames[0][0]
            sn = self.camera_name_to_sn.get(cam_name, cam_name)
            if sn not in self.intrinsics:
                continue

            frames.sort(key=lambda x: x[3])
            for start in range(0, len(frames) - self.sequence_length + 1, step):
                seq = frames[start:start + self.sequence_length]
                if all(os.path.exists(p[1]) and os.path.exists(p[2]) for p in seq):
                    all_seqs.append((cam_name, seq))

        split_keys = self._load_split_keys()
        if split_keys:
            filtered = []
            for folder, seq in all_seqs:
                if self._sequence_keys(folder, seq) & split_keys:
                    filtered.append((folder, seq))
            return filtered

        if self.val_split is None or self.val_split <= 0:
            return all_seqs

        random.seed(self.seed)
        random.shuffle(all_seqs)
        split_idx = int(len(all_seqs) * (1 - self.val_split))
        return all_seqs[:split_idx] if self.train else all_seqs[split_idx:]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        cam_name, seq = self.sequences[idx]
        sn = self.camera_name_to_sn.get(cam_name, cam_name)
        fx, fy, cx, cy = self.intrinsics[sn]

        if self.return_raw:
            frame = seq[-1] if self.single_frame else seq[0]
            img_path, lab_path = frame[1], frame[2]
            img = cv2.imread(img_path)
            if img is None:
                return self.__getitem__((idx + 1) % len(self.sequences))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            data = np.load(lab_path)
            kp_cam = data["joint_3d"]
            if kp_cam.ndim == 3:
                kp_cam = kp_cam.squeeze(0)
            kp_cam = kp_cam.astype(np.float32)

            mask = (
                (kp_cam[:, 2] > 0)
                & ~np.isnan(kp_cam).any(axis=1)
                & ~np.isinf(kp_cam).any(axis=1)
            )
            kp_2d = project_points(kp_cam, (fx, fy, cx, cy))
            image_h, image_w = img.shape[:2]
            center, bbox_size = bbox_from_keypoints(kp_2d, mask, image_w, image_h)

            if self.train:
                img = apply_image_augment(img, make_image_augment_params())

            return {
                "img_raw": img,
                "joints_3d": torch.from_numpy(kp_cam).float(),
                "valid_mask": torch.from_numpy(mask).bool(),
                "intrinsics": torch.tensor([fx, fy, cx, cy], dtype=torch.float32),
                "K": torch.from_numpy(make_intrinsics_matrix((fx, fy, cx, cy))).float(),
                "box_center": torch.from_numpy(center).float(),
                "box_size": torch.tensor(bbox_size, dtype=torch.float32),
                "img_size": torch.tensor([image_w, image_h], dtype=torch.float32),
                "img_path": img_path,
                "label_path": lab_path,
            }

        augment_params = None
        if self.train:
            augment_params = {
                'do_color_jitter': random.random() < 0.8,
                'do_blur': random.random() < 0.3,
                'do_noise': random.random() < 0.5,
                'do_cutout': random.random() < 0.5,
                'brightness': 0.2,
                'contrast': 0.2,
                'saturation': 0.2,
                'hue': 0.05,
                'blur_ksize': random.choice([3, 5, 7]),
                'blur_sigma': random.uniform(0.5, 1.5),
                'noise_std': random.uniform(0.01, 0.05),
                'cutout_max_h': 60,
                'cutout_max_w': 60,
                'cutout_n_holes': random.randint(1, 2),
            }

        rgb_seq, kp_seq, kp_cam_seq = [], [], []
        infos, valid_mask = [], []

        for _, img_path, lab_path, _ in seq:
            try:
                img = cv2.imread(img_path)
                if img is None:
                    raise ValueError(f"图像读取失败: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                data = np.load(lab_path)
                kp_cam = data["joint_3d"]
                if kp_cam.ndim == 3:
                    kp_cam = kp_cam.squeeze(0)

                mask = (
                    (kp_cam[:, 2] > 0)
                    & ~np.isnan(kp_cam).any(axis=1)
                    & ~np.isinf(kp_cam).any(axis=1)
                )
                valid_mask.append(torch.from_numpy(mask).bool())

                img_t, kp_t, info = canonical_transform(
                    image=img,
                    keypoints_3d=kp_cam,
                    cam_in=[fx, fy, cx, cy],
                    target_size=self.target_size,
                    target_focal=self.target_focal,
                    is_train=self.train,
                    augment_params=augment_params
                )

                rgb_seq.append(img_t)
                kp_seq.append(kp_t)
                kp_cam_seq.append(torch.from_numpy(kp_cam).float())
                infos.append(info)

            except Exception as e:
                print(f"警告: 帧加载失败 {img_path}, 错误: {str(e)}")
                return self.__getitem__((idx + 1) % len(self.sequences))

        return {
            "rgb_seq": torch.stack(rgb_seq),
            "keypoints_3d_seq": torch.stack(kp_seq),
            "keypoints_3d_cam_seq": torch.stack(kp_cam_seq),
            "transform_infos": infos,
            "valid_mask": torch.stack(valid_mask),
        }


DexYCBSequenceDataset = DexYCBFixedSplitDataset