from __future__ import annotations

import csv
import json
import pickle
import random
import sys
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch

try:
    from mmcv.utils import Config
except ImportError:
    from mmengine import Config

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from nvf.datasets.dexycb_single_frame import normalize_image, resize_pad_image
from nvf.models.nvf_joint_baseline import NVFJointBaseline

HO3D_TO_MODEL_JOINT_ORDER = [
    0,
    5, 6, 7,
    9, 10, 11,
    17, 18, 19,
    13, 14, 15,
    1, 2, 3, 4,
    8, 12, 16, 20,
]


def as_plain(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: as_plain(v) for k, v in value.items()}
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(cfg, checkpoint: str, device: torch.device) -> NVFJointBaseline:
    model = NVFJointBaseline(cfg).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state.get("model", state)))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not strictly match this code. "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"first_missing={missing[:5]}, first_unexpected={unexpected[:5]}"
        )
    print(f"Loaded checkpoint: {checkpoint}")
    return model


def project_points(points_3d: np.ndarray, intrinsics: list[float]) -> np.ndarray:
    fx, fy, cx, cy = intrinsics
    z = np.clip(points_3d[:, 2], 1e-6, None)
    u = fx * points_3d[:, 0] / z + cx
    v = fy * points_3d[:, 1] / z + cy
    return np.stack([u, v], axis=1).astype(np.float32)


def bbox_from_keypoints(points_2d: np.ndarray, valid: np.ndarray, width: int, height: int):
    visible = points_2d[valid]
    if len(visible) < 2:
        return np.array([width * 0.5, height * 0.5], dtype=np.float32), float(max(width, height))
    x1, y1 = visible.min(axis=0)
    x2, y2 = visible.max(axis=0)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    size = float(max(x2 - x1, y2 - y1, 1.0))
    return center, size


def mpjpe_scalar(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return torch.linalg.norm((pred - gt) * 1000.0, dim=-1).mean().item()


def root_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return torch.linalg.norm((pred[:, :, 0] - gt[:, :, 0]) * 1000.0, dim=-1).mean().item()


def root_relative_mpjpe(pred: torch.Tensor, gt: torch.Tensor) -> float:
    return mpjpe_scalar(pred - pred[:, :, :1], gt - gt[:, :, :1])


def pck_auc(pred: torch.Tensor, gt: torch.Tensor, max_threshold: float = 50.0, step: float = 1.0) -> float:
    err = torch.linalg.norm((pred - gt) * 1000.0, dim=-1).reshape(-1)
    thresholds = torch.arange(0.0, max_threshold + step, step, device=err.device)
    pck = torch.stack([(err <= thr).float().mean() for thr in thresholds])
    return (torch.trapz(pck, thresholds) / max_threshold).item()


def pa_mpjpe_scalar(pred: torch.Tensor, gt: torch.Tensor) -> float:
    flat_pred = pred.reshape(-1, pred.shape[-2], 3)
    flat_gt = gt.reshape(-1, gt.shape[-2], 3)
    values = []
    for x, y in zip(flat_pred, flat_gt):
        x = x * 1000.0
        y = y * 1000.0
        x0 = x - x.mean(dim=0, keepdim=True)
        y0 = y - y.mean(dim=0, keepdim=True)
        h = x0.T @ y0
        u, _, vt = torch.linalg.svd(h)
        r = u @ vt
        if torch.det(r) < 0:
            vt[-1] *= -1
            r = u @ vt
        xr = x0 @ r
        scale = torch.trace(xr.T @ y0) / torch.clamp(torch.trace(xr.T @ xr), min=1e-8)
        values.append(torch.linalg.norm(scale * xr - y0, dim=-1).mean())
    return torch.stack(values).mean().item()


def velocity_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    pred_vel = pred[:, 1:] - pred[:, :-1]
    gt_vel = gt[:, 1:] - gt[:, :-1]
    return torch.linalg.norm((pred_vel - gt_vel) * 1000.0, dim=-1).mean().item()


def acceleration_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    pred_acc = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
    gt_acc = gt[:, 2:] - 2.0 * gt[:, 1:-1] + gt[:, :-2]
    return torch.linalg.norm((pred_acc - gt_acc) * 1000.0, dim=-1).mean().item()


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    return {
        "mpjpe_mm": mpjpe_scalar(pred, gt),
        "pa_mpjpe_mm": pa_mpjpe_scalar(pred, gt),
        "auc_0_50": pck_auc(pred, gt),
        "root_error_mm": root_error(pred, gt),
        "root_relative_mpjpe_mm": root_relative_mpjpe(pred, gt),
        "velocity_error_mm_per_frame": velocity_error(pred, gt),
        "acceleration_error_mm_per_frame2": acceleration_error(pred, gt),
    }


def build_clips(items, folder_getter, sort_key, eval_window: int, group_size: int):
    by_folder = {}
    for item in items:
        by_folder.setdefault(folder_getter(item), []).append(item)
    clips = []
    for folder in by_folder:
        ordered = sorted(by_folder[folder], key=sort_key)
        usable = (len(ordered) // group_size) * group_size
        for offset in range(0, usable, eval_window):
            clip = ordered[offset:offset + eval_window]
            if len(clip) == eval_window:
                clips.append(clip)
    return clips


def save_summary_csv(path: Path, summary: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(f"Saved final metrics CSV: {path}")


def normalize_ho3d_frame_name(line: str) -> str:
    item = line.strip().replace("\\", "/")
    parts = PurePosixPath(item).parts
    if len(parts) >= 3 and parts[-2] == "rgb":
        return str(PurePosixPath(*parts[-3:]))
    if len(parts) >= 2:
        seq = parts[-2]
        stem = PurePosixPath(parts[-1]).stem
        return str(PurePosixPath(seq) / "rgb" / f"{stem}.jpg")
    raise ValueError(f"Invalid HO3D selected frame entry: {line}")


def load_ho3d_files(image_root: Path, selected_frames: str | None) -> list[str]:
    if selected_frames and Path(selected_frames).exists():
        return [
            normalize_ho3d_frame_name(line)
            for line in Path(selected_frames).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    files = sorted(image_root.glob("*/rgb/*.jpg"), key=lambda p: (p.parts[-3], p.name))
    return [str(PurePosixPath(p.parts[-3]) / "rgb" / p.name) for p in files]


def ho3d_record_loader(image_root: Path, z_sign: float):
    def load(rel_rgb: str):
        image_path = image_root / rel_rgb
        meta_path = image_path.parent.parent / "meta" / (image_path.stem + ".pkl")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        joints = np.asarray(meta["handJoints3D"], dtype=np.float32).copy()
        joints = joints[HO3D_TO_MODEL_JOINT_ORDER].copy()
        joints[:, 2] *= z_sign
        cam = np.asarray(meta["camMat"], dtype=np.float32)
        intrinsics = [float(cam[0, 0]), float(cam[1, 1]), float(cam[0, 2]), float(cam[1, 2])]
        return image_path, joints, intrinsics

    return load


def load_interhand_records(val_cfg: dict) -> list[dict]:
    ann_root = Path(val_cfg["annotation_root"])
    image_root = Path(val_cfg["image_root"])
    selected = [line.strip() for line in Path(val_cfg["selected_frames"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    data = json.load(open(ann_root / "InterHand2.6M_val_data.json", encoding="utf-8"))
    joint = json.load(open(ann_root / "InterHand2.6M_val_joint_3d.json", encoding="utf-8"))
    camera = json.load(open(ann_root / "InterHand2.6M_val_camera.json", encoding="utf-8"))
    images = {img["file_name"]: img for img in data["images"]}
    annotations = {ann["image_id"]: ann for ann in data["annotations"]}

    records = []
    for rel in selected:
        img = images[rel]
        ann = annotations[img["id"]]
        if ann["hand_type"] != val_cfg.get("hand_type", "right"):
            continue
        cap = str(img["capture"])
        cam = str(img["camera"])
        frame = str(img["frame_idx"])
        joint_record = joint[cap][frame]
        if joint_record["hand_type"] != val_cfg.get("hand_type", "right"):
            continue
        joints_world_mm = np.asarray(joint_record["world_coord"][:21], dtype=np.float32)
        rot = np.asarray(camera[cap]["camrot"][cam], dtype=np.float32)
        pos = np.asarray(camera[cap]["campos"][cam], dtype=np.float32).reshape(3)
        joints_cam = (rot @ (joints_world_mm - pos).T).T.astype(np.float32) / 1000.0
        fx, fy = camera[cap]["focal"][cam]
        cx, cy = camera[cap]["princpt"][cam]
        records.append(
            {
                "file_name": rel,
                "folder": str(PurePosixPath(rel).parent),
                "frame_idx": int(img["frame_idx"]),
                "image_path": image_root / rel,
                "joints_cam": joints_cam,
                "intrinsics": [float(fx), float(fy), float(cx), float(cy)],
            }
        )
    return records


def interhand_record_loader(record: dict):
    return record["image_path"], record["joints_cam"], record["intrinsics"]


def make_batch(image_path: Path, joints_3d: np.ndarray, intrinsics: list[float], target_size, bbox_rescale_factor: float):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_h, image_w = image_rgb.shape[:2]

    valid_mask = (joints_3d[:, 2] > 0) & ~np.isnan(joints_3d).any(axis=1) & ~np.isinf(joints_3d).any(axis=1)
    points_2d = project_points(joints_3d, intrinsics)
    center, bbox_size = bbox_from_keypoints(points_2d, valid_mask, image_w, image_h)
    bbox_size *= float(bbox_rescale_factor)

    image_resized, K, _, _, _ = resize_pad_image(image_rgb, intrinsics, target_size)
    img_tensor = normalize_image(image_resized)
    joints_2d = project_points(joints_3d, intrinsics)
    joints_2d[:, 0] = joints_2d[:, 0]
    joints_2d[:, 1] = joints_2d[:, 1]

    return {
        "img": img_tensor.unsqueeze(0),
        "K": torch.from_numpy(K).float().unsqueeze(0),
        "gt": torch.from_numpy(joints_3d.astype(np.float32)).unsqueeze(0),
        "valid_mask": torch.from_numpy(valid_mask).bool().unsqueeze(0),
    }

