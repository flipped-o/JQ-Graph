import torch
import torch.nn as nn
import torch.nn.functional as F


class HandPose3DLoss(nn.Module):
    """
    HandPose3D loss for DexYCB / sequence JQGraph

    支持：
    - 模型输出 (B,21,3) 或 (B,T,21,3)
    - GT 为 (B,21,3) 或 (B,T,21,3)
    - 有效关键点掩码过滤无效3D点
    - 2D重投影损失（强约束XY，无额外2D标注）
    - 骨骼长度损失、角度损失、时序平滑损失
    """

    def __init__(
        self,
        lambda_pose=1.0,
        lambda_root=0.5,
        lambda_bone=0.2,
        lambda_angle=0.01,
        lambda_smooth=0.01,
        lambda_2d=0.5,
    ):
        super().__init__()
        self.lambda_pose = lambda_pose
        self.lambda_root = lambda_root
        self.lambda_bone = lambda_bone
        self.lambda_angle = lambda_angle
        self.lambda_smooth = lambda_smooth
        self.lambda_2d = lambda_2d

        # 规范空间固定相机内参
        self.target_focal = 1000.0
        self.cx = 259.0
        self.cy = 259.0

        # 21 hand joints bone topology (MANO hand)
        self.register_buffer(
            "bone_edges",
            torch.tensor([
                [0, 1], [1, 2], [2, 3], [3, 4],
                [0, 5], [5, 6], [6, 7], [7, 8],
                [0, 9], [9, 10], [10, 11], [11, 12],
                [0, 13], [13, 14], [14, 15], [15, 16],
                [0, 17], [17, 18], [18, 19], [19, 20]
            ], dtype=torch.long)
        )

    def forward(self, pred_abs, gt, valid_mask=None):
        """
        Args:
            pred_abs: (B,21,3) or (B,T,21,3) – 模型预测（规范空间）
            gt:       (B,21,3) or (B,T,21,3) – 真值（规范空间）
            valid_mask: (B,21) or (B,T,21) – 有效关键点掩码（True=有效，可选）
        Returns:
            total_loss: torch.Tensor
            loss_dict: dict
        """
        loss_dict = {}
        device = pred_abs.device

        # 数值稳定性：裁剪极端预测值（规范空间手部通常不超过 ±1 米）
        pred_abs = torch.clamp(pred_abs, min=-10.0, max=10.0)
        if torch.isnan(pred_abs).any() or torch.isinf(pred_abs).any():
            pred_abs = torch.nan_to_num(pred_abs, nan=0.0, posinf=5.0, neginf=-5.0)

        # ------------------- 统一处理输入维度 -------------------
        if pred_abs.dim() == 4:
            B, T, J, _ = pred_abs.shape
            is_sequence = True
            if gt.dim() == 3:
                gt = gt.unsqueeze(1).expand(-1, T, -1, -1)
        else:
            is_sequence = False
            B, J, _ = pred_abs.shape
            T = 1
            pred_abs = pred_abs.unsqueeze(1)        # (B,1,J,3)
            gt = gt.unsqueeze(1) if gt.dim() == 3 else gt[:, -1:]

        # ------------------- 处理有效掩码 -------------------
        if valid_mask is not None:
            if valid_mask.dim() == 2:
                valid_mask = valid_mask.unsqueeze(1)  # (B,1,J)
            valid_mask_3d = valid_mask.unsqueeze(-1).expand(-1, -1, -1, 3).to(device)
            valid_count = valid_mask_3d.sum().clamp(min=1.0)
        else:
            valid_mask_3d = None
            valid_count = torch.tensor(B * T * J * 3, device=device)

        # ------------------- 1. Pose L1 loss -------------------
        loss_pose = F.l1_loss(pred_abs, gt, reduction='sum') / valid_count
        loss_dict["pose_l1"] = loss_pose.item()

        # ------------------- 2. Root-relative loss -------------------
        pred_rel = pred_abs - pred_abs[:, :, 0:1]
        gt_rel = gt - gt[:, :, 0:1]
        loss_root = F.l1_loss(pred_rel, gt_rel, reduction='sum') / valid_count
        loss_dict["root"] = loss_root.item()

        # ------------------- 3. Bone length loss -------------------
        loss_bone = self._bone_length_loss(pred_abs, gt, valid_mask_3d)
        loss_dict["bone"] = loss_bone.item()

        # ------------------- 4. Angle loss -------------------
        if self.lambda_angle > 0:
            loss_angle = self._angle_loss(pred_abs, gt, valid_mask_3d)
            loss_dict["angle"] = loss_angle.item()
        else:
            loss_angle = torch.tensor(0.0, device=device)

        # ------------------- 5. Temporal smoothness loss -------------------
        if self.lambda_smooth > 0 and T > 1:
            pred_diff = pred_abs[:, 1:] - pred_abs[:, :-1]
            if valid_mask_3d is not None:
                mask_diff = valid_mask_3d[:, 1:]
                pred_diff = torch.where(mask_diff, pred_diff, torch.zeros_like(pred_diff))
                smooth_count = mask_diff.sum().clamp(min=1.0)
                loss_smooth = torch.sum(pred_diff ** 2) / smooth_count
            else:
                loss_smooth = torch.mean(pred_diff ** 2)
            loss_dict["smooth"] = loss_smooth.item()
        else:
            loss_smooth = torch.tensor(0.0, device=device)

        # ------------------- 6. 2D Reprojection loss -------------------
        if self.lambda_2d > 0:
            loss_2d = self._reprojection_2d_loss(pred_abs, gt, valid_mask)
            loss_dict["reproj_2d"] = loss_2d.item()
        else:
            loss_2d = torch.tensor(0.0, device=device)
            loss_dict["reproj_2d"] = 0.0

        # ------------------- Total loss -------------------
        total_loss = (
            self.lambda_pose * loss_pose +
            self.lambda_root * loss_root +
            self.lambda_bone * loss_bone +
            self.lambda_angle * loss_angle +
            self.lambda_smooth * loss_smooth +
            self.lambda_2d * loss_2d
        )

        return total_loss, loss_dict

    def _reprojection_2d_loss(self, pred_3d, gt_3d, valid_mask=None):
        """3D → 规范空间2D投影，计算L1损失，带数值稳定性保护"""
        eps = 1e-6


        pred_3d = torch.clamp(pred_3d, min=-10.0, max=10.0)
        gt_3d   = torch.clamp(gt_3d,   min=-10.0, max=10.0)

        X_p, Y_p, Z_p = pred_3d[..., 0], pred_3d[..., 1], pred_3d[..., 2].clamp(min=eps)
        X_g, Y_g, Z_g = gt_3d[..., 0], gt_3d[..., 1], gt_3d[..., 2].clamp(min=eps)

        # 针孔投影
        pred_u = self.target_focal * X_p / Z_p + self.cx
        pred_v = self.target_focal * Y_p / Z_p + self.cy
        gt_u   = self.target_focal * X_g / Z_g + self.cx
        gt_v   = self.target_focal * Y_g / Z_g + self.cy

        # 防止投影结果溢出
        pred_u = torch.clamp(pred_u, min=-1e6, max=1e6)
        pred_v = torch.clamp(pred_v, min=-1e6, max=1e6)
        gt_u   = torch.clamp(gt_u,   min=-1e6, max=1e6)
        gt_v   = torch.clamp(gt_v,   min=-1e6, max=1e6)

        pred_2d = torch.stack([pred_u, pred_v], dim=-1)
        gt_2d   = torch.stack([gt_u, gt_v], dim=-1)

        if valid_mask is not None:
            if valid_mask.dim() == 2:
                valid_mask = valid_mask.unsqueeze(1)
            valid_mask_2d = valid_mask.unsqueeze(-1).expand(-1, -1, -1, 2).to(pred_3d.device)
            # 仅对有效位置计算损失
            pred_2d = torch.where(valid_mask_2d, pred_2d, torch.zeros_like(pred_2d))
            gt_2d   = torch.where(valid_mask_2d, gt_2d,   torch.zeros_like(gt_2d))
            valid_2d_count = valid_mask_2d.sum().clamp(min=1.0)
            loss = F.l1_loss(pred_2d, gt_2d, reduction='sum') / valid_2d_count
        else:
            loss = F.l1_loss(pred_2d, gt_2d)

        # 兜底：若仍产生 inf/nan，返回 0
        if torch.isinf(loss) or torch.isnan(loss):
            print("Warning: reprojection loss is inf/NaN, returning 0.0")
            return torch.tensor(0.0, device=pred_3d.device)

        return loss

    def _bone_length_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges
        p_start = pred[..., edges[:, 0], :]
        p_end   = pred[..., edges[:, 1], :]
        g_start = gt[..., edges[:, 0], :]
        g_end   = gt[..., edges[:, 1], :]

        p_len = torch.norm(p_end - p_start, dim=-1) + 1e-8
        g_len = torch.norm(g_end - g_start, dim=-1) + 1e-8

        if valid_mask is not None:
            mask_start = valid_mask[..., edges[:, 0], 0]
            mask_end = valid_mask[..., edges[:, 1], 0]
            bone_mask = mask_start & mask_end
            p_len = torch.where(bone_mask, p_len, torch.zeros_like(p_len))
            g_len = torch.where(bone_mask, g_len, torch.zeros_like(g_len))
            valid_bone_count = bone_mask.sum().clamp(min=1.0)
            return F.l1_loss(p_len, g_len, reduction='sum') / valid_bone_count
        return F.l1_loss(p_len, g_len)

    def _angle_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges
        p_vec = F.normalize(pred[..., edges[:, 1], :] - pred[..., edges[:, 0], :], dim=-1)
        g_vec = F.normalize(gt[..., edges[:, 1], :] - gt[..., edges[:, 0], :], dim=-1)
        cosine = (p_vec * g_vec).sum(dim=-1)

        if valid_mask is not None:
            mask_start = valid_mask[..., edges[:, 0], 0]
            mask_end = valid_mask[..., edges[:, 1], 0]
            bone_mask = mask_start & mask_end
            cosine = torch.where(bone_mask, cosine, torch.zeros_like(cosine))
            valid_bone_count = bone_mask.sum().clamp(min=1.0)
            return (1 - cosine).sum() / valid_bone_count
        return (1 - cosine).mean()