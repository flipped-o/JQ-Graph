import os
from contextlib import contextmanager

import torch
import torch.nn as nn


@contextmanager
def pushd(path):
    old_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


class WiLoRJointBaseline(nn.Module):
    """WiLoR adapted to the single-frame DexYCB camera-space joint task."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        wilor_cfg = cfg.model.get("wilor", {})
        self.project_root = cfg.get("project_root", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
        wilor_root = wilor_cfg.get("root", None) or self.project_root
        self.wilor_root = os.path.abspath(wilor_root)
        cfg_path = wilor_cfg.get("cfg_path", None) or os.path.join(
            self.wilor_root, "pretrained_models", "model_config.yaml"
        )
        self.cfg_path = self._resolve_path(cfg_path)
        self.use_pred_cam_t = wilor_cfg.get("use_pred_cam_t", True)
        self.use_vitpose_backbone = wilor_cfg.get("use_vitpose_backbone", True)
        self.vitpose_backbone_path = wilor_cfg.get(
            "vitpose_backbone_path",
            "pretrained_models/training_data/vitpose_backbone.pth",
        )
        self.mano_model_path = wilor_cfg.get("mano_model_path", os.path.join("mano_data", "MANO_RIGHT.pkl"))
        self.mano_mean_params_path = wilor_cfg.get(
            "mano_mean_params_path",
            os.path.join("mano_data", "mano_mean_params.npz"),
        )

        from wilor.configs import get_config
        from wilor.models import WiLoR

        with pushd(self.wilor_root):
            self.wilor_cfg = get_config(self.cfg_path, update_cachedir=False)
            self._patch_wilor_cfg()
            self.wilor = WiLoR(self.wilor_cfg, init_renderer=False)

    def _resolve_path(self, file_path):
        if os.path.isabs(file_path):
            return file_path
        return os.path.abspath(os.path.join(self.wilor_root, file_path))

    def _resolve_mano_dir(self):
        mano_path = self._resolve_path(self.mano_model_path)
        if os.path.isfile(mano_path):
            return os.path.dirname(mano_path), mano_path
        expected_file = os.path.join(mano_path, "MANO_RIGHT.pkl")
        if os.path.isfile(expected_file):
            return mano_path, expected_file
        raise FileNotFoundError(
            "MANO_RIGHT.pkl was not found. Expected either a file path or a "
            f"directory containing MANO_RIGHT.pkl, got {mano_path}."
        )

    def _patch_wilor_cfg(self):
        self.wilor_cfg.defrost()
        if self.use_vitpose_backbone:
            vitpose_path = self._resolve_path(self.vitpose_backbone_path)
            if not os.path.isfile(vitpose_path):
                raise FileNotFoundError(
                    "vitpose_backbone.pth was requested but not found at "
                    f"{vitpose_path}. Put the file there or set "
                    "cfg.model.wilor.vitpose_backbone_path to its actual path."
                )
            self.wilor_cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS = vitpose_path
        elif "PRETRAINED_WEIGHTS" in self.wilor_cfg.MODEL.BACKBONE:
            self.wilor_cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
        if "ADVERSARIAL" in self.wilor_cfg.LOSS_WEIGHTS:
            self.wilor_cfg.LOSS_WEIGHTS.ADVERSARIAL = 0.0

        mano_dir, _ = self._resolve_mano_dir()
        mean_params_path = self._resolve_path(self.mano_mean_params_path)
        if not os.path.isfile(mean_params_path):
            raise FileNotFoundError(
                "mano_mean_params.npz was not found at "
                f"{mean_params_path}. Set cfg.model.wilor.mano_mean_params_path to its actual path."
            )
        self.wilor_cfg.MANO.DATA_DIR = mano_dir
        self.wilor_cfg.MANO.MODEL_PATH = mano_dir
        self.wilor_cfg.MANO.MEAN_PARAMS = mean_params_path
        self.wilor_cfg.MODEL.IMAGE_SIZE = 256
        self.wilor_cfg.freeze()

    def forward(self, img):
        if img.shape[-2:] != (256, 256):
            img = torch.nn.functional.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
        out = self.wilor({"img": img})
        joints = out["pred_keypoints_3d"]
        if self.use_pred_cam_t and "pred_cam_t" in out:
            joints = joints + out["pred_cam_t"].unsqueeze(1)
        return joints
