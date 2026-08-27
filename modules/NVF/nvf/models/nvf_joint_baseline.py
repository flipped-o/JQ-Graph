from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.model.HGPIFuNet import HGPIFuNet


class NVFJointBaseline(nn.Module):
    """Adapter that trains NVF's voting field as a direct 21-joint regressor."""

    def __init__(self, cfg):
        super().__init__()
        model_cfg = cfg.model.get("nvf", {})
        self.image_size = int(model_cfg.get("image_size", 224))
        self.query_grid_size = int(model_cfg.get("query_grid_size", 16))
        self.query_depth_bins = int(model_cfg.get("query_depth_bins", 16))
        self.num_query_points = int(model_cfg.get("num_query_points", self.query_grid_size ** 2 * self.query_depth_bins))
        self.depth_min, self.depth_max = [float(x) for x in model_cfg.get("depth_range", (0.1, 1.5))]
        self.ball_radius = float(model_cfg.get("ball_radius", 80.0))
        self.volume_length = float(model_cfg.get("volume_length", 1000.0))
        self.use_topk = bool(model_cfg.get("use_topk", False))
        self.topk = int(model_cfg.get("topk", 128))

        opt = self._build_nvf_options(model_cfg)
        self.nvf_net = HGPIFuNet(opt, projection_mode="perspective")

    def forward(self, img, K):
        if K is None:
            raise ValueError("K is required for NVF camera-space point sampling")

        img, K_model = self._resize_image_and_intrinsics(img, K)
        points = self._sample_query_points(K_model, img.device, img.dtype)
        calibs = self._make_calibrations(K_model)
        transforms = self._make_pixel_to_grid_transform(img.shape[0], img.device, img.dtype)
        shapes = img.new_ones((img.shape[0], 1))
        _, _, votes, _ = self.nvf_net(img, points, calibs, shapes, transforms=transforms)
        return self._recover_joints(votes, points)

    def _build_nvf_options(self, model_cfg):
        return SimpleNamespace(
            num_views=1,
            img_size=[self.image_size, self.image_size],
            use_vote=True,
            out_type="pysdf",
            use_tanh=True,
            clamp_dist=float(model_cfg.get("clamp_dist", 5.0)),
            norm_clamp_dist=float(model_cfg.get("norm_clamp_dist", 0.1)),
            use_shape=False,
            use_scale=True,
            rdist_norm=str(model_cfg.get("rdist_norm", "uvf")),
            wks_size=list(model_cfg.get("wks_size", [500, 500, 1050])),
            wks_z_shift=int(model_cfg.get("wks_z_shift", 675)),
            init_type=str(model_cfg.get("init_type", "xavier")),
            init_gain=float(model_cfg.get("init_gain", 0.02)),
            norm=str(model_cfg.get("norm", "group")),
            num_stack=int(model_cfg.get("num_stack", 4)),
            num_hourglass=int(model_cfg.get("num_hourglass", 2)),
            skip_hourglass=bool(model_cfg.get("skip_hourglass", False)),
            hg_down=str(model_cfg.get("hg_down", "ave_pool")),
            hourglass_dim=int(model_cfg.get("hourglass_dim", 256)),
            mlp_dim=list(model_cfg.get("mlp_dim", [258, 1024, 512, 256, 128, 1])),
            mlp_dim_vote=list(model_cfg.get("mlp_dim_vote", [258, 1024, 512, 256, 128, 85])),
            no_residual=bool(model_cfg.get("no_residual", False)),
        )

    def _resize_image_and_intrinsics(self, img, K):
        _, _, h, w = img.shape
        if h == self.image_size and w == self.image_size:
            return img, K.to(device=img.device, dtype=img.dtype)

        scale_x = self.image_size / float(w)
        scale_y = self.image_size / float(h)
        img = F.interpolate(img, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        K_model = K.to(device=img.device, dtype=img.dtype).clone()
        K_model[:, 0, 0] *= scale_x
        K_model[:, 0, 2] *= scale_x
        K_model[:, 1, 1] *= scale_y
        K_model[:, 1, 2] *= scale_y
        return img, K_model

    def _sample_query_points(self, K, device, dtype):
        batch_size = K.shape[0]
        grid = torch.linspace(0.0, self.image_size - 1.0, self.query_grid_size, device=device, dtype=dtype)
        vv, uu = torch.meshgrid(grid, grid, indexing="ij")
        depths = torch.linspace(self.depth_min, self.depth_max, self.query_depth_bins, device=device, dtype=dtype)
        uu = uu.reshape(1, -1, 1).expand(batch_size, -1, self.query_depth_bins)
        vv = vv.reshape(1, -1, 1).expand(batch_size, -1, self.query_depth_bins)
        zz = depths.reshape(1, 1, -1).expand(batch_size, self.query_grid_size * self.query_grid_size, -1)

        uu = uu.reshape(batch_size, -1)
        vv = vv.reshape(batch_size, -1)
        zz = zz.reshape(batch_size, -1)
        if uu.shape[1] > self.num_query_points:
            uu = uu[:, :self.num_query_points]
            vv = vv[:, :self.num_query_points]
            zz = zz[:, :self.num_query_points]

        fx = K[:, 0, 0:1].clamp(min=1e-6)
        fy = K[:, 1, 1:2].clamp(min=1e-6)
        cx = K[:, 0, 2:3]
        cy = K[:, 1, 2:3]
        xx = (uu - cx) / fx * zz
        yy = (vv - cy) / fy * zz
        return torch.stack([xx, yy, zz], dim=1)

    def _make_calibrations(self, K):
        batch_size = K.shape[0]
        calibs = K.new_zeros((batch_size, 3, 4))
        calibs[:, :3, :3] = K
        return calibs

    def _make_pixel_to_grid_transform(self, batch_size, device, dtype):
        transforms = torch.zeros((batch_size, 2, 3), device=device, dtype=dtype)
        transforms[:, 0, 0] = 2.0 / max(1.0, float(self.image_size - 1))
        transforms[:, 1, 1] = 2.0 / max(1.0, float(self.image_size - 1))
        transforms[:, 0, 2] = -1.0
        transforms[:, 1, 2] = -1.0
        return transforms

    def _recover_joints(self, votes, points):
        heat_logits = votes[:, :, 0, :]
        heat_for_dist = torch.sigmoid(heat_logits)
        direction = F.normalize(votes[:, :, 1:, :], dim=2)
        distance = (1.0 - heat_for_dist) * (self.ball_radius / self.volume_length)
        candidates = points.unsqueeze(1) + direction * distance.unsqueeze(2)

        if self.use_topk:
            k = min(self.topk, heat_logits.shape[-1])
            topw, topi = torch.topk(heat_logits, k=k, dim=-1)
            gather_idx = topi.unsqueeze(2).expand(-1, -1, 3, -1)
            candidates = candidates.gather(-1, gather_idx)
            weights = torch.softmax(topw, dim=-1).unsqueeze(2)
        else:
            weights = torch.softmax(heat_logits, dim=-1).unsqueeze(2)
        joints = (candidates * weights).sum(dim=-1)
        return torch.nan_to_num(joints, nan=0.0, posinf=5.0, neginf=-5.0)
