import torch
import torch.nn as nn
import torch.nn.functional as F


class HandPose3DCameraLoss(nn.Module):
    """Single-frame hand pose loss computed directly in original camera coordinates."""

    def __init__(
        self,
        lambda_pose=1.0,
        lambda_root=0.5,
        lambda_bone=0.2,
        lambda_angle=0.01,
        lambda_smooth=0.0,
        lambda_2d=0.002,
    ):
        super().__init__()
        self.lambda_pose = lambda_pose
        self.lambda_root = lambda_root
        self.lambda_bone = lambda_bone
        self.lambda_angle = lambda_angle
        self.lambda_smooth = lambda_smooth
        self.lambda_2d = lambda_2d
        self.register_buffer(
            "bone_edges",
            torch.tensor(
                [
                    [0, 1], [1, 2], [2, 3], [3, 4],
                    [0, 5], [5, 6], [6, 7], [7, 8],
                    [0, 9], [9, 10], [10, 11], [11, 12],
                    [0, 13], [13, 14], [14, 15], [15, 16],
                    [0, 17], [17, 18], [18, 19], [19, 20],
                ],
                dtype=torch.long,
            ),
        )

    def forward(self, pred_cam, gt_cam, valid_mask=None, intrinsics=None):
        pred_cam = torch.nan_to_num(torch.clamp(pred_cam, min=-10.0, max=10.0), nan=0.0, posinf=5.0, neginf=-5.0)
        gt_cam = torch.nan_to_num(torch.clamp(gt_cam, min=-10.0, max=10.0), nan=0.0, posinf=5.0, neginf=-5.0)

        if valid_mask is None:
            mask3d = torch.ones_like(pred_cam, dtype=torch.bool)
            valid_count = torch.tensor(pred_cam.numel(), device=pred_cam.device, dtype=pred_cam.dtype)
        else:
            mask3d = valid_mask.to(pred_cam.device).unsqueeze(-1).expand_as(pred_cam)
            valid_count = mask3d.sum().clamp(min=1).to(pred_cam.dtype)

        diff = torch.where(mask3d, pred_cam - gt_cam, torch.zeros_like(pred_cam))
        loss_pose = diff.abs().sum() / valid_count

        pred_rel = pred_cam - pred_cam[:, 0:1]
        gt_rel = gt_cam - gt_cam[:, 0:1]
        rel_diff = torch.where(mask3d, pred_rel - gt_rel, torch.zeros_like(pred_rel))
        loss_root = rel_diff.abs().sum() / valid_count

        loss_bone = self._bone_length_loss(pred_cam, gt_cam, valid_mask)
        loss_angle = self._angle_loss(pred_cam, gt_cam, valid_mask) if self.lambda_angle > 0 else pred_cam.new_tensor(0.0)
        loss_smooth = pred_cam.new_tensor(0.0)
        if self.lambda_2d > 0 and intrinsics is not None:
            loss_2d = self._reprojection_2d_loss(pred_cam, gt_cam, intrinsics, valid_mask)
        else:
            loss_2d = pred_cam.new_tensor(0.0)

        total = (
            self.lambda_pose * loss_pose
            + self.lambda_root * loss_root
            + self.lambda_bone * loss_bone
            + self.lambda_angle * loss_angle
            + self.lambda_smooth * loss_smooth
            + self.lambda_2d * loss_2d
        )
        return total, {
            "pose_l1": loss_pose.detach().item(),
            "root": loss_root.detach().item(),
            "bone": loss_bone.detach().item(),
            "angle": loss_angle.detach().item(),
            "smooth": loss_smooth.detach().item(),
            "reproj_2d": loss_2d.detach().item(),
        }

    def _project(self, points, intrinsics):
        fx, fy, cx, cy = intrinsics[:, 0], intrinsics[:, 1], intrinsics[:, 2], intrinsics[:, 3]
        z = points[..., 2].clamp(min=1e-6)
        u = fx[:, None] * points[..., 0] / z + cx[:, None]
        v = fy[:, None] * points[..., 1] / z + cy[:, None]
        return torch.stack([u, v], dim=-1).clamp(min=-1e6, max=1e6)

    def _reprojection_2d_loss(self, pred_cam, gt_cam, intrinsics, valid_mask=None):
        pred_2d = self._project(pred_cam, intrinsics)
        gt_2d = self._project(gt_cam, intrinsics)
        if valid_mask is None:
            loss = F.l1_loss(pred_2d, gt_2d)
        else:
            mask2d = valid_mask.to(pred_cam.device).unsqueeze(-1).expand_as(pred_2d)
            diff = torch.where(mask2d, pred_2d - gt_2d, torch.zeros_like(pred_2d))
            loss = diff.abs().sum() / mask2d.sum().clamp(min=1).to(pred_cam.dtype)
        return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

    def _bone_length_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges.to(pred.device)
        p_len = torch.norm(pred[:, edges[:, 1]] - pred[:, edges[:, 0]], dim=-1)
        g_len = torch.norm(gt[:, edges[:, 1]] - gt[:, edges[:, 0]], dim=-1)
        if valid_mask is None:
            return F.l1_loss(p_len, g_len)
        bone_mask = valid_mask[:, edges[:, 0]].to(pred.device) & valid_mask[:, edges[:, 1]].to(pred.device)
        diff = torch.where(bone_mask, p_len - g_len, torch.zeros_like(p_len))
        return diff.abs().sum() / bone_mask.sum().clamp(min=1).to(pred.dtype)

    def _angle_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges.to(pred.device)
        p_vec = F.normalize(pred[:, edges[:, 1]] - pred[:, edges[:, 0]], dim=-1)
        g_vec = F.normalize(gt[:, edges[:, 1]] - gt[:, edges[:, 0]], dim=-1)
        loss = 1.0 - (p_vec * g_vec).sum(dim=-1)
        if valid_mask is None:
            return loss.mean()
        bone_mask = valid_mask[:, edges[:, 0]].to(pred.device) & valid_mask[:, edges[:, 1]].to(pred.device)
        loss = torch.where(bone_mask, loss, torch.zeros_like(loss))
        return loss.sum() / bone_mask.sum().clamp(min=1).to(pred.dtype)
