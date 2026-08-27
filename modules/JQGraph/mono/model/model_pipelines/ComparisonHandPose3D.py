import os
import sys
from copy import deepcopy

import cv2
import numpy as np
import torch
import torch.nn as nn

from ....mono.utils.comparison_profiles import get_comparison_profile


def _ensure_repo_root(path):
    path = os.path.abspath(str(path))
    if path not in sys.path:
        sys.path.insert(0, path)
    return path


def _normalize_image(image):
    image = image.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    image = (image - mean) / std
    return torch.from_numpy(image).permute(2, 0, 1).float()


def _resize_pad_image(image, intrinsics, target_size):
    target_h, target_w = target_size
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
    return image, K


def _crop_resize_square(image, box_center, box_size, target_size, intrinsics=None, rescale_factor=2.0):
    target_h, target_w = target_size
    center_x = float(box_center[0].item() if torch.is_tensor(box_center) else box_center[0])
    center_y = float(box_center[1].item() if torch.is_tensor(box_center) else box_center[1])
    crop_size = max(float(box_size.item() if torch.is_tensor(box_size) else box_size) * float(rescale_factor), 1.0)
    x0 = center_x - crop_size * 0.5
    y0 = center_y - crop_size * 0.5

    h, w = image.shape[:2]
    x1 = int(np.floor(x0))
    y1 = int(np.floor(y0))
    x2 = int(np.ceil(x0 + crop_size))
    y2 = int(np.ceil(y0 + crop_size))

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)
    if pad_left or pad_top or pad_right or pad_bottom:
        image = cv2.copyMakeBorder(
            image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0],
        )
        x1 += pad_left
        y1 += pad_top

    patch = image[y1:y1 + int(np.ceil(crop_size)), x1:x1 + int(np.ceil(crop_size))]
    if patch.shape[0] <= 0 or patch.shape[1] <= 0:
        patch = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        patch = cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    if intrinsics is None:
        return patch, None

    fx, fy, cx, cy = [float(v) for v in intrinsics]
    scale = target_w / float(max(crop_size, 1.0))
    K = np.array(
        [
            [fx * scale, 0.0, (cx - x0) * scale],
            [0.0, fy * scale, (cy - y0) * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return patch, K


def _load_state_dict_flexible(model, checkpoint_path):
    if not checkpoint_path:
        return
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state.get("model", state)))
    model_state = model.state_dict()
    compatible = {}
    for key, value in state.items():
        candidates = [key]
        if key.startswith("module."):
            candidates.append(key[len("module."):])
        parts = key.split(".", 1)
        if len(parts) == 2:
            candidates.append(parts[1])
            if parts[1].startswith("module."):
                candidates.append(parts[1][len("module."):])
        for candidate in candidates:
            if candidate in model_state and tuple(model_state[candidate].shape) == tuple(value.shape):
                compatible[candidate] = value
                break
    if not compatible:
        raise RuntimeError(f"No compatible comparison checkpoint weights found: {checkpoint_path}")
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"Loaded comparison checkpoint: {checkpoint_path} "
        f"(compatible={len(compatible)}/{len(model_state)}, "
        f"missing={len(missing)}, unexpected={len(unexpected)})"
    )


class ComparisonHandPose3D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        profile_name = cfg.comparison.get("name", None)
        if not profile_name:
            raise KeyError("cfg.comparison.name is required")
        self.profile = get_comparison_profile(profile_name)
        self.builder = self.profile["builder"]
        self.input_size = int(self.profile["input_size"])
        self.cfg = cfg

        repo_root = _ensure_repo_root(self.profile["repo_root"])
        self.repo_root = repo_root
        self.weight_root = self.profile["weight_root"]

        model_cfg = deepcopy(cfg)
        model_cfg.project_root = repo_root
        model_cfg.weight_root = str(self.weight_root)
        model_cfg.load_from = str(self.profile["checkpoint_path"])
        self._configure_model_cfg(model_cfg)

        if self.builder == "hamer":
            model_cfg.allow_pretrained = True
            model_cfg.use_backbone_pretrained = True
            model_cfg.hamer_model_config = str(self.profile["hamer_model_config"])
            from hamer.compare.model import HaMeRSingleFrame

            self.model = HaMeRSingleFrame(model_cfg)
        elif self.builder == "cmr":
            from cmr.models.cmr_joint_baseline import CMRJointBaseline

            self.model = CMRJointBaseline(model_cfg)
            _load_state_dict_flexible(self.model, model_cfg.load_from)
        elif self.builder == "meshgraphormer":
            model_cfg.model.meshgraphormer["load_graphormer_checkpoint"] = False
            from meshgraphormer.models.meshgraphormer_joint_baseline import MeshGraphormerJointBaseline

            self.model = MeshGraphormerJointBaseline(model_cfg)
            _load_state_dict_flexible(self.model, model_cfg.load_from)
        elif self.builder == "nvf":
            from nvf.models.nvf_joint_baseline import NVFJointBaseline

            self.model = NVFJointBaseline(model_cfg)
            _load_state_dict_flexible(self.model, model_cfg.load_from)
        elif self.builder == "wilor":
            from wilor.models.wilor_joint_baseline import WiLoRJointBaseline

            self.model = WiLoRJointBaseline(model_cfg)
            _load_state_dict_flexible(self.model, model_cfg.load_from)
        else:
            raise KeyError(f"Unknown comparison builder: {self.builder}")

    def _configure_model_cfg(self, model_cfg):
        if self.builder == "hamer":
            model_cfg.allow_pretrained = True
            model_cfg.use_backbone_pretrained = True
            model_cfg.hamer_model_config = str(self.profile["hamer_model_config"])
        elif self.builder == "cmr":
            model_cfg.model.cmr = dict(
                in_channels=3,
                out_channels=[64, 128, 256, 512],
                backbone="ResNet18",
                ds_factors=[2, 2, 2, 2],
                seq_length=[27, 27, 27, 27],
                dilation=[1, 1, 1, 1],
            )
        elif self.builder == "meshgraphormer":
            model_cfg.model.meshgraphormer = dict(
                arch="hrnet-w64",
                model_name_or_path="src/modeling/bert/bert-base-uncased/",
                config_name="",
                input_feat_dim="2051,512,128",
                hidden_feat_dim="1024,256,64",
                which_gcn="0,0,1",
                mesh_type="hand",
                drop_out=0.1,
                num_hidden_layers=4,
                hidden_size=-1,
                num_attention_heads=4,
                intermediate_size=-1,
                hrnet_yaml="models/hrnet/cls_hrnet_w64_sgd_lr5e-2_wd1e-4_bs32_x100.yaml",
                hrnet_checkpoint="models/hrnet/hrnetv2_w64_imagenet_pretrained.pth",
                graphormer_checkpoint="models/graphormer_release/graphormer_hand_state_dict.bin",
                load_graphormer_checkpoint=False,
                mano_root="/hy-tmp/weight/_DATA/data/mano",
            )
        elif self.builder == "nvf":
            model_cfg.model.nvf = dict(
                image_size=224,
                num_query_points=4096,
                query_grid_size=16,
                query_depth_bins=16,
                depth_range=(0.1, 1.5),
                ball_radius=80.0,
                volume_length=1000.0,
                use_topk=False,
                topk=128,
                num_stack=4,
                num_hourglass=2,
                hourglass_dim=256,
                hg_down="ave_pool",
                norm="group",
            )
        elif self.builder == "wilor":
            model_cfg.model.wilor = dict(
                root=None,
                cfg_path=None,
                use_pred_cam_t=True,
                use_vitpose_backbone=True,
                vitpose_backbone_path=str(self.weight_root / "vitpose_backbone.pth"),
                mano_model_path=str(self.weight_root / "_DATA" / "data" / "mano" / "MANO_RIGHT.pkl"),
                mano_mean_params_path=str(self.weight_root / "_DATA" / "data" / "mano_mean_params.npz"),
            )

    def forward(self, batch):
        if self.builder == "hamer":
            return self._forward_hamer(batch)
        if self.builder == "cmr":
            return self._forward_cmr(batch)
        if self.builder == "meshgraphormer":
            return self._forward_meshgraphormer(batch)
        if self.builder == "nvf":
            return self._forward_nvf(batch)
        if self.builder == "wilor":
            return self._forward_wilor(batch)
        raise KeyError(self.builder)

    def _batch_images(self, batch):
        images = batch["img_raw"]
        if isinstance(images, torch.Tensor):
            images = [img.detach().cpu().numpy() for img in images]
        elif len(images) > 0 and torch.is_tensor(images[0]):
            images = [img.detach().cpu().numpy() for img in images]
        return images

    def _forward_hamer(self, batch):
        device = next(self.model.parameters()).device
        imgs = []
        box_center = batch["box_center"].to(device)
        box_size = batch["box_size"].to(device)
        img_size = batch["img_size"].to(device)
        intrinsics = batch["intrinsics"].to(device)

        for i, img in enumerate(self._batch_images(batch)):
            patch, _ = _crop_resize_square(img, box_center[i], box_size[i], (self.input_size, self.input_size))
            patch = torch.from_numpy(patch).permute(2, 0, 1).float()
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1) * 255.0
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1) * 255.0
            patch = (patch - mean) / std
            imgs.append(patch)

        batch_model = {
            "img": torch.stack(imgs, dim=0).to(device),
            "box_center": box_center,
            "box_size": box_size,
            "img_size": img_size,
            "intrinsics": intrinsics,
        }
        out = self.model(batch_model)
        return out["pred_keypoints_3d_cam"]

    def _forward_cmr(self, batch):
        device = next(self.model.parameters()).device
        imgs = []
        for i, img in enumerate(self._batch_images(batch)):
            patch, _ = _crop_resize_square(
                img,
                batch["box_center"][i],
                batch["box_size"][i],
                (self.input_size, self.input_size),
            )
            imgs.append(_normalize_image(patch))
        preds = self.model(torch.stack(imgs, dim=0).to(device))
        return preds

    def _forward_meshgraphormer(self, batch):
        device = next(self.model.parameters()).device
        imgs = []
        Ks = []
        for i, img in enumerate(self._batch_images(batch)):
            intrinsics = batch["intrinsics"][i].cpu().numpy()
            patch, K = _crop_resize_square(
                img,
                batch["box_center"][i],
                batch["box_size"][i],
                (self.input_size, self.input_size),
                intrinsics=intrinsics,
            )
            imgs.append(_normalize_image(patch))
            Ks.append(torch.from_numpy(K).float())
        imgs = torch.stack(imgs, dim=0).to(device)
        Ks = torch.stack(Ks, dim=0).to(device)
        return self.model(imgs, K=Ks)

    def _forward_nvf(self, batch):
        device = next(self.model.parameters()).device
        imgs = []
        Ks = []
        for i, img in enumerate(self._batch_images(batch)):
            intrinsics = batch["intrinsics"][i].cpu().numpy()
            patch, K = _crop_resize_square(
                img,
                batch["box_center"][i],
                batch["box_size"][i],
                (self.input_size, self.input_size),
                intrinsics=intrinsics,
            )
            imgs.append(_normalize_image(patch))
            Ks.append(torch.from_numpy(K).float())
        imgs = torch.stack(imgs, dim=0).to(device)
        Ks = torch.stack(Ks, dim=0).to(device)
        return self.model(imgs, Ks)

    def _forward_wilor(self, batch):
        device = next(self.model.parameters()).device
        imgs = []
        for i, img in enumerate(self._batch_images(batch)):
            patch, _ = _crop_resize_square(
                img,
                batch["box_center"][i],
                batch["box_size"][i],
                (self.input_size, self.input_size),
            )
            imgs.append(_normalize_image(patch))
        imgs = torch.stack(imgs, dim=0).to(device)
        return self.model(imgs)
