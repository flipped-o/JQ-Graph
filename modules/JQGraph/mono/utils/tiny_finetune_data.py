import json
import pickle
import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .canonical_transform import canonical_transform
from .comparison_utils import apply_image_augment, bbox_from_keypoints, make_image_augment_params, make_intrinsics_matrix, project_points
from modules.configs.dataset.split_manifest import build_sequence_key, load_split_manifest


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


def sequence_augment_params():
    return {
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


def numeric_key(path: Path):
    try:
        return int(path.stem)
    except ValueError:
        return 10**12


class HO3DTinySequenceDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split='train',
        sequence_length=8,
        frame_interval=8,
        train=True,
        max_samples=None,
        train_samples=None,
        target_size=(518, 518),
        target_focal=1000.0,
        z_sign=-1.0,
        seed=42,
        single_frame=False,
        return_raw=False,
        split_file=None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.train = train
        self.max_samples = max_samples if max_samples is not None else train_samples
        self.target_size = target_size
        self.target_focal = target_focal
        self.z_sign = float(z_sign)
        self.seed = seed
        self.single_frame = single_frame
        self.return_raw = return_raw
        self.split_file = split_file
        self.sequences = self._build_sequences()
        if self.max_samples:
            self.sequences = self.sequences[:int(self.max_samples)]
        print(f"HO3D tiny {split} sequences: {len(self.sequences)}")

    def _sequence_key(self, seq):
        seq_dir = Path(seq[0][0]).parent.parent
        rel_seq_dir = seq_dir.relative_to(self.root_dir / self.split).as_posix()
        frame_ids = ",".join(Path(img_path).stem for img_path, _ in seq)
        return build_sequence_key(self.split, rel_seq_dir, frame_ids)

    def _build_sequences(self):
        split_root = self.root_dir / self.split
        sequences = []
        for seq_dir in sorted([p for p in split_root.iterdir() if p.is_dir()], key=lambda p: p.name):
            rgb_dir = seq_dir / 'rgb'
            meta_dir = seq_dir / 'meta'
            if not rgb_dir.exists() or not meta_dir.exists():
                continue
            frames = []
            for img_path in sorted(rgb_dir.glob('*.jpg'), key=numeric_key):
                meta_path = meta_dir / f'{img_path.stem}.pkl'
                if meta_path.exists():
                    frames.append((img_path, meta_path))
            usable = (len(frames) // self.sequence_length) * self.sequence_length
            for start in range(0, usable, self.sequence_length):
                seq = frames[start:start + self.sequence_length]
                if len(seq) == self.sequence_length:
                    sequences.append(seq)
        if self.split_file:
            manifest = load_split_manifest(self.split_file)
            if manifest is None:
                raise FileNotFoundError(f"固定 split 文件不存在: {self.split_file}")
            items = manifest.get("items", [])
            key_to_seq = {self._sequence_key(seq): seq for seq in sequences}
            selected = []
            for item in items:
                key = item.get("key") if isinstance(item, dict) else item
                seq = key_to_seq.get(key)
                if seq is not None:
                    selected.append(seq)
            return selected
        return sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if self.return_raw:
            rec = seq[-1] if self.single_frame else seq[0]
            try:
                img_path, meta_path = rec
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"failed to read image: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                with open(meta_path, 'rb') as f:
                    meta = pickle.load(f)
                kp_cam = np.asarray(meta['handJoints3D'], dtype=np.float32)[HO3D_TO_MODEL_JOINT_ORDER].copy()
                kp_cam[:, 2] *= self.z_sign
                cam = np.asarray(meta['camMat'], dtype=np.float32)
                cam_in = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
                mask = (kp_cam[:, 2] > 0) & ~np.isnan(kp_cam).any(axis=1) & ~np.isinf(kp_cam).any(axis=1)
                kp_2d = project_points(kp_cam, cam_in)
                image_h, image_w = img.shape[:2]
                center, bbox_size = bbox_from_keypoints(kp_2d, mask, image_w, image_h)
                if self.train:
                    img = apply_image_augment(img, make_image_augment_params())

                return {
                    "img_raw": img,
                    "joints_3d": torch.from_numpy(kp_cam).float(),
                    "valid_mask": torch.from_numpy(mask).bool(),
                    "intrinsics": torch.tensor(cam_in, dtype=torch.float32),
                    "K": torch.from_numpy(make_intrinsics_matrix(cam_in)).float(),
                    "box_center": torch.from_numpy(center).float(),
                    "box_size": torch.tensor(bbox_size, dtype=torch.float32),
                    "img_size": torch.tensor([image_w, image_h], dtype=torch.float32),
                    "img_path": str(img_path),
                    "label_path": str(meta_path),
                }
            except Exception as e:
                print(f"warning: failed to load HO3D raw frame {img_path}: {e}")
                return self.__getitem__((idx + 1) % len(self.sequences))

        augment_params = sequence_augment_params() if self.train else None
        rgb_seq, kp_seq, kp_cam_seq, infos, valid_mask = [], [], [], [], []

        for img_path, meta_path in seq:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"failed to read image: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                with open(meta_path, 'rb') as f:
                    meta = pickle.load(f)
                kp_cam = np.asarray(meta['handJoints3D'], dtype=np.float32)[HO3D_TO_MODEL_JOINT_ORDER].copy()
                kp_cam[:, 2] *= self.z_sign

                cam = np.asarray(meta['camMat'], dtype=np.float32)
                cam_in = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
                mask = (kp_cam[:, 2] > 0) & ~np.isnan(kp_cam).any(axis=1) & ~np.isinf(kp_cam).any(axis=1)

                img_t, kp_t, info = canonical_transform(
                    image=img,
                    keypoints_3d=kp_cam,
                    cam_in=cam_in,
                    target_size=self.target_size,
                    target_focal=self.target_focal,
                    is_train=self.train,
                    augment_params=augment_params,
                )
                rgb_seq.append(img_t)
                kp_seq.append(kp_t)
                kp_cam_seq.append(torch.from_numpy(kp_cam).float())
                infos.append(info)
                valid_mask.append(torch.from_numpy(mask).bool())
            except Exception as e:
                print(f"warning: failed to load HO3D frame {img_path}: {e}")
                return self.__getitem__((idx + 1) % len(self.sequences))

        return {
            'rgb_seq': torch.stack(rgb_seq),
            'keypoints_3d_seq': torch.stack(kp_seq),
            'keypoints_3d_cam_seq': torch.stack(kp_cam_seq),
            'transform_infos': infos,
            'valid_mask': torch.stack(valid_mask),
        }


class InterHandTinySequenceDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split='train',
        sequence_length=8,
        frame_interval=8,
        train=True,
        max_samples=None,
        train_samples=None,
        target_size=(518, 518),
        target_focal=1000.0,
        seed=42,
        single_frame=False,
        return_raw=False,
        split_file=None,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.train = train
        self.max_samples = max_samples if max_samples is not None else train_samples
        self.target_size = target_size
        self.target_focal = target_focal
        self.seed = seed
        self.single_frame = single_frame
        self.return_raw = return_raw
        self.split_file = split_file
        self.image_root = self.root_dir / 'InterHand2.6M_5fps_batch1' / 'images' / split
        self.records = self._load_records()
        self.sequences = self._build_sequences()
        if self.max_samples:
            self.sequences = self.sequences[:int(self.max_samples)]
        print(f"InterHand tiny {split} sequences: {len(self.sequences)}")

    def _load_records(self):
        path = self.root_dir / self.split / f'InterHand2.6M_{self.split}_right_hand_16k_combined.json'
        with open(path, encoding='utf-8') as f:
            records = json.load(f)
        for rec in records:
            rec['file_name'] = rec['file_name'].replace('\\', '/')
            rec['folder'] = str(PurePosixPath(rec['file_name']).parent)
            rec['frame_idx'] = int(rec['frame_idx'])
        return records

    def _sequence_key(self, seq):
        parts = [f"{rec['folder']}:{int(rec['frame_idx']):06d}" for rec in seq]
        return build_sequence_key(self.split, ",".join(parts))

    def _build_sequences(self):
        by_folder = {}
        for rec in self.records:
            if (self.image_root / rec['file_name']).exists():
                by_folder.setdefault(rec['folder'], []).append(rec)

        sequences = []
        for folder in sorted(by_folder):
            items = sorted(by_folder[folder], key=lambda r: (r['frame_idx'], r['file_name']))
            usable = (len(items) // self.sequence_length) * self.sequence_length
            for start in range(0, usable, self.sequence_length):
                seq = items[start:start + self.sequence_length]
                if len(seq) == self.sequence_length:
                    sequences.append(seq)
        if self.split_file:
            manifest = load_split_manifest(self.split_file)
            if manifest is None:
                raise FileNotFoundError(f"固定 split 文件不存在: {self.split_file}")
            items = manifest.get("items", [])
            key_to_seq = {self._sequence_key(seq): seq for seq in sequences}
            selected = []
            for item in items:
                key = item.get("key") if isinstance(item, dict) else item
                seq = key_to_seq.get(key)
                if seq is not None:
                    selected.append(seq)
            return selected
        return sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        if self.return_raw:
            rec = seq[-1] if self.single_frame else seq[0]
            try:
                img_path = self.image_root / rec['file_name']
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"failed to read image: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                kp_cam = np.asarray(rec['right_hand_joints_camera_m'], dtype=np.float32)
                kp_cam = kp_cam[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()
                joint_valid = np.asarray(rec.get('right_hand_joint_valid', [[1.0]] * 21), dtype=np.float32).reshape(-1)
                joint_valid = joint_valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
                mask = (joint_valid > 0.5) & (kp_cam[:, 2] > 0) & ~np.isnan(kp_cam).any(axis=1) & ~np.isinf(kp_cam).any(axis=1)
                cam_param = rec['camera_param']
                fx, fy = cam_param['focal']
                cx, cy = cam_param['princpt']
                cam_in = [float(fx), float(fy), float(cx), float(cy)]
                kp_2d = project_points(kp_cam, cam_in)
                image_h, image_w = img.shape[:2]
                center, bbox_size = bbox_from_keypoints(kp_2d, mask, image_w, image_h)
                if self.train:
                    img = apply_image_augment(img, make_image_augment_params())

                return {
                    "img_raw": img,
                    "joints_3d": torch.from_numpy(kp_cam).float(),
                    "valid_mask": torch.from_numpy(mask).bool(),
                    "intrinsics": torch.tensor(cam_in, dtype=torch.float32),
                    "K": torch.from_numpy(make_intrinsics_matrix(cam_in)).float(),
                    "box_center": torch.from_numpy(center).float(),
                    "box_size": torch.tensor(bbox_size, dtype=torch.float32),
                    "img_size": torch.tensor([image_w, image_h], dtype=torch.float32),
                    "img_path": str(img_path),
                    "label_path": None,
                }
            except Exception as e:
                print(f"warning: failed to load InterHand raw frame {rec.get('file_name')}: {e}")
                return self.__getitem__((idx + 1) % len(self.sequences))

        augment_params = sequence_augment_params() if self.train else None
        rgb_seq, kp_seq, kp_cam_seq, infos, valid_mask = [], [], [], [], []

        for rec in seq:
            try:
                img_path = self.image_root / rec['file_name']
                img = cv2.imread(str(img_path))
                if img is None:
                    raise ValueError(f"failed to read image: {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                kp_cam = np.asarray(rec['right_hand_joints_camera_m'], dtype=np.float32)
                kp_cam = kp_cam[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER].copy()

                joint_valid = np.asarray(rec.get('right_hand_joint_valid', [[1.0]] * 21), dtype=np.float32).reshape(-1)
                joint_valid = joint_valid[INTERHAND_RIGHT_TO_MODEL_JOINT_ORDER]
                mask = (joint_valid > 0.5) & (kp_cam[:, 2] > 0) & ~np.isnan(kp_cam).any(axis=1) & ~np.isinf(kp_cam).any(axis=1)

                cam_param = rec['camera_param']
                fx, fy = cam_param['focal']
                cx, cy = cam_param['princpt']
                cam_in = [float(fx), float(fy), float(cx), float(cy)]

                img_t, kp_t, info = canonical_transform(
                    image=img,
                    keypoints_3d=kp_cam,
                    cam_in=cam_in,
                    target_size=self.target_size,
                    target_focal=self.target_focal,
                    is_train=self.train,
                    augment_params=augment_params,
                )
                rgb_seq.append(img_t)
                kp_seq.append(kp_t)
                kp_cam_seq.append(torch.from_numpy(kp_cam).float())
                infos.append(info)
                valid_mask.append(torch.from_numpy(mask).bool())
            except Exception as e:
                print(f"warning: failed to load InterHand frame {rec.get('file_name')}: {e}")
                return self.__getitem__((idx + 1) % len(self.sequences))

        return {
            'rgb_seq': torch.stack(rgb_seq),
            'keypoints_3d_seq': torch.stack(kp_seq),
            'keypoints_3d_cam_seq': torch.stack(kp_cam_seq),
            'transform_infos': infos,
            'valid_mask': torch.stack(valid_mask),
        }
