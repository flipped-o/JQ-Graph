import torch
import torch.nn as nn
import torch.nn.functional as F


class HandPose3DLoss(nn.Module):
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

    def forward(self, pred_abs, gt_abs, valid_mask=None, K=None, gt_2d=None):
        pred_abs = torch.nan_to_num(pred_abs, nan=0.0, posinf=5.0, neginf=-5.0)
        gt_abs = torch.nan_to_num(gt_abs, nan=0.0, posinf=5.0, neginf=-5.0)
        if pred_abs.dim() != 3:
            raise ValueError(f"Expected pred_abs with shape (B,21,3), got {tuple(pred_abs.shape)}")
        if gt_abs.dim() == 4:
            gt_abs = gt_abs[:, -1]

        if valid_mask is not None:
            valid_mask = valid_mask.to(dtype=torch.bool, device=pred_abs.device)
            valid_3d = valid_mask.unsqueeze(-1).expand_as(pred_abs)
            loss_pose = torch.abs(pred_abs - gt_abs).masked_fill(~valid_3d, 0.0).sum() / valid_3d.sum().clamp(min=1)
        else:
            loss_pose = F.l1_loss(pred_abs, gt_abs)

        pred_rel = pred_abs - pred_abs[:, 0:1]
        gt_rel = gt_abs - gt_abs[:, 0:1]
        if valid_mask is not None:
            valid_3d = valid_mask.unsqueeze(-1).expand_as(pred_abs)
            loss_root = torch.abs(pred_rel - gt_rel).masked_fill(~valid_3d, 0.0).sum() / valid_3d.sum().clamp(min=1)
        else:
            loss_root = F.l1_loss(pred_rel, gt_rel)

        loss_bone = self._bone_length_loss(pred_abs, gt_abs, valid_mask)
        loss_angle = self._angle_loss(pred_abs, gt_abs, valid_mask) if self.lambda_angle > 0 else pred_abs.new_tensor(0.0)
        loss_smooth = pred_abs.new_tensor(0.0)
        if self.lambda_2d > 0:
            if K is None:
                raise ValueError("K must be provided when lambda_2d > 0")
            loss_2d = self._reprojection_2d_loss(pred_abs, gt_abs, K, valid_mask, gt_2d=gt_2d)
        else:
            loss_2d = pred_abs.new_tensor(0.0)

        total = (
            self.lambda_pose * loss_pose
            + self.lambda_root * loss_root
            + self.lambda_bone * loss_bone
            + self.lambda_angle * loss_angle
            + self.lambda_smooth * loss_smooth
            + self.lambda_2d * loss_2d
        )
        return total, {
            "pose_l1": loss_pose.item(),
            "root": loss_root.item(),
            "bone": loss_bone.item(),
            "angle": loss_angle.item(),
            "smooth": loss_smooth.item(),
            "reproj_2d": loss_2d.item(),
        }

    def _bone_length_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges.to(pred.device)
        diff = torch.abs(
            torch.norm(pred[:, edges[:, 1]] - pred[:, edges[:, 0]], dim=-1)
            - torch.norm(gt[:, edges[:, 1]] - gt[:, edges[:, 0]], dim=-1)
        )
        if valid_mask is not None:
            bone_mask = valid_mask[:, edges[:, 0]] & valid_mask[:, edges[:, 1]]
            return diff.masked_fill(~bone_mask, 0.0).sum() / bone_mask.sum().clamp(min=1)
        return diff.mean()

    def _angle_loss(self, pred, gt, valid_mask=None):
        edges = self.bone_edges.to(pred.device)
        p_vec = F.normalize(pred[:, edges[:, 1]] - pred[:, edges[:, 0]], dim=-1)
        g_vec = F.normalize(gt[:, edges[:, 1]] - gt[:, edges[:, 0]], dim=-1)
        diff = 1.0 - (p_vec * g_vec).sum(dim=-1)
        if valid_mask is not None:
            bone_mask = valid_mask[:, edges[:, 0]] & valid_mask[:, edges[:, 1]]
            return diff.masked_fill(~bone_mask, 0.0).sum() / bone_mask.sum().clamp(min=1)
        return diff.mean()

    def _reprojection_2d_loss(self, pred, gt, K, valid_mask=None, gt_2d=None):
        K = K.to(device=pred.device, dtype=pred.dtype)
        pred_2d = self._project_points(pred, K)
        if gt_2d is None:
            target_2d = self._project_points(gt, K)
        else:
            target_2d = gt_2d.to(device=pred.device, dtype=pred.dtype)

        diff = torch.abs(pred_2d - target_2d)
        depth_valid = pred[..., 2] > 1e-4
        valid = depth_valid if valid_mask is None else (valid_mask.to(pred.device).bool() & depth_valid)
        valid_2d = valid.unsqueeze(-1).expand_as(diff)
        return diff.masked_fill(~valid_2d, 0.0).sum() / valid_2d.sum().clamp(min=1)

    @staticmethod
    def _project_points(points, K):
        z = points[..., 2].clamp(min=1e-4)
        u = K[:, None, 0, 0] * points[..., 0] / z + K[:, None, 0, 2]
        v = K[:, None, 1, 1] * points[..., 1] / z + K[:, None, 1, 2]
        return torch.stack([u, v], dim=-1).clamp(min=-1e6, max=1e6)
