import os
import inspect

import numpy as np
import torch
import torch.nn as nn

# chumpy 依赖老接口；Python 3.11 已删除 inspect.getargspec。
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# chumpy 也可能依赖 NumPy 旧别名；NumPy 2.x 已删除这些名字。
for _name, _value in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "unicode": str,
}.items():
    if not hasattr(np, _name):
        setattr(np, _name, _value)

from hamer.configs import get_config
from hamer.models.hamer import HAMER


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length=5000.0):
    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, b = box_center[:, 0], box_center[:, 1], box_size
    w_2, h_2 = img_w / 2.0, img_h / 2.0
    bs = b * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / bs
    tx = (2 * (cx - w_2) / bs) + cam_bbox[:, 1]
    ty = (2 * (cy - h_2) / bs) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


class HaMeRSingleFrame(nn.Module):
    """HaMeR wrapper that returns 21 joints in the original camera coordinate system."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.model_cfg = get_config(cfg.hamer_model_config, update_cachedir=False)
        self._maybe_disable_backbone_pretrained_weights()
        self.hamer = HAMER(self.model_cfg, init_renderer=False)

        checkpoint = cfg.get("load_from", None)
        if not checkpoint:
            print("No full HaMeR checkpoint will be loaded.")
        else:
            if not cfg.get("allow_pretrained", False):
                raise ValueError(
                    "Full HaMeR checkpoint loading is disabled. "
                    "Set cfg.allow_pretrained=True only for an intentional full-checkpoint baseline."
                )
            self._load_checkpoint(checkpoint)

    def _maybe_disable_backbone_pretrained_weights(self):
        backbone_cfg = self.model_cfg.MODEL.BACKBONE
        if not backbone_cfg.get("PRETRAINED_WEIGHTS", None):
            return

        if self.cfg.get("use_backbone_pretrained", True):
            print(f"Using backbone pretrained weights: {backbone_cfg.PRETRAINED_WEIGHTS}")
            return

        pretrained_path = backbone_cfg.PRETRAINED_WEIGHTS
        self.model_cfg.defrost()
        self.model_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        self.model_cfg.freeze()
        print(f"Ignoring backbone pretrained weights: {pretrained_path}")

    def _load_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"HaMeR checkpoint not found: {checkpoint_path}")

        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(checkpoint_path, map_location="cpu")

        state_dict = ckpt.get("state_dict", ckpt)
        model_state = self.hamer.state_dict()
        compatible = {}
        for key, value in state_dict.items():
            clean_key = key
            if clean_key.startswith("hamer."):
                clean_key = clean_key[len("hamer."):]
            elif clean_key.startswith("module.hamer."):
                clean_key = clean_key[len("module.hamer."):]
            elif clean_key.startswith("module."):
                clean_key = clean_key[len("module."):]
            if clean_key in model_state and tuple(model_state[clean_key].shape) == tuple(value.shape):
                compatible[clean_key] = value

        if not compatible:
            raise RuntimeError(f"No compatible HaMeR checkpoint weights found: {checkpoint_path}")

        missing, unexpected = self.hamer.load_state_dict(compatible, strict=False)
        print(
            f"Loaded HaMeR checkpoint: {checkpoint_path} "
            f"(compatible={len(compatible)}/{len(model_state)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)})"
        )

    def forward(self, batch):
        out = self.hamer({"img": batch["img"]})
        pred_cam = out["pred_cam"].clone()

        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        intrinsics = batch["intrinsics"].float()
        focal = 0.5 * (intrinsics[:, 0] + intrinsics[:, 1])

        cam_t_full = cam_crop_to_full(
            pred_cam,
            box_center,
            box_size,
            img_size,
            focal_length=focal,
        )
        pred_keypoints_cam = out["pred_keypoints_3d"] + cam_t_full[:, None, :]

        out["pred_cam_t_full"] = cam_t_full
        out["pred_keypoints_3d_cam"] = pred_keypoints_cam
        return out
