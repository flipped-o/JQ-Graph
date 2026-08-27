import torch
import numpy as np


def mpjpe(pred_abs: torch.Tensor, gt_abs: torch.Tensor):
    """
    Mean Per Joint Position Error (Protocol #1)

    Input:
        pred_abs:
            (B, J, 3) or (B, T, J, 3)
        gt_abs:
            (B, J, 3) or (B, T, J, 3)

    Return:
        float  or  torch.Tensor (T,)
    """

    if pred_abs.dim() == 3:
        if gt_abs.dim() == 4:
            gt_abs = gt_abs[:, -1]

        diff = pred_abs - gt_abs
        error = torch.norm(diff * 1000.0, dim=-1)

        return error.mean().item()

    B, T, J, _ = pred_abs.shape

    if gt_abs.dim() == 3:
        gt_abs = gt_abs.unsqueeze(1).expand(-1, T, -1, -1)

    diff = pred_abs - gt_abs
    error = torch.norm(diff * 1000.0, dim=-1)

    per_joint_error = error.mean(dim=-1)
    per_frame_error = per_joint_error.mean(dim=0)

    return per_frame_error


def pa_mpjpe(pred_abs: torch.Tensor, gt_abs: torch.Tensor):
    """
    Procrustes Aligned MPJPE (Protocol #2)

    Includes:
        - translation
        - rotation
        - scale
    """

    def _pa_single(pred, gt):

        pred = pred * 1000.0
        gt = gt * 1000.0

        pred_c = pred - pred.mean(dim=1, keepdim=True)
        gt_c = gt - gt.mean(dim=1, keepdim=True)

        B = pred.shape[0]
        errors = []

        for i in range(B):

            X = pred_c[i]
            Y = gt_c[i]

            H = X.T @ Y

            U, _, Vt = torch.linalg.svd(H)

            R = U @ Vt

            if torch.det(R) < 0:
                Vt[-1, :] *= -1
                R = U @ Vt

            XR = X @ R

            scale = torch.trace(XR.T @ Y) / torch.trace(XR.T @ XR)

            aligned = scale * XR

            err = torch.norm(aligned - Y, dim=-1).mean().item()

            errors.append(err)

        return sum(errors) / B

    if pred_abs.dim() == 3:

        if gt_abs.dim() == 4:
            gt_abs = gt_abs[:, -1]

        return _pa_single(pred_abs, gt_abs)

    B, T, J, _ = pred_abs.shape

    if gt_abs.dim() == 3:
        gt_abs = gt_abs.unsqueeze(1).expand(-1, T, -1, -1)

    per_frame = []

    for t in range(T):

        pred_t = pred_abs[:, t, :, :]
        gt_t = gt_abs[:, t, :, :]

        per_frame.append(_pa_single(pred_t, gt_t))

    return torch.tensor(per_frame)


def auc(
    pred_abs: torch.Tensor,
    gt_abs: torch.Tensor,
    thresholds=None,
    step=1.0,
    max_threshold=50.0,
):
    """
    AUC for PCK curve

    Input:
        (B,J,3) or (B,T,J,3)

    Return:
        float or (T,)
    """

    if thresholds is None:
        thresholds = np.arange(0, max_threshold + step, step)

    def _auc_single(pred, gt):

        diff = torch.norm((pred - gt) * 1000.0, dim=-1)

        acc = []

        for thr in thresholds:

            correct = (diff <= thr).float().mean(dim=1)

            acc.append(correct.mean().item())

        try:
            area = np.trapz(acc, thresholds)
        except AttributeError:
            area = np.trapezoid(acc, thresholds)

        return area / max_threshold

    if pred_abs.dim() == 3:

        if gt_abs.dim() == 4:
            gt_abs = gt_abs[:, -1]

        return _auc_single(pred_abs, gt_abs)

    B, T, J, _ = pred_abs.shape

    if gt_abs.dim() == 3:
        gt_abs = gt_abs.unsqueeze(1).expand(-1, T, -1, -1)

    per_frame = []

    for t in range(T):

        pred_t = pred_abs[:, t, :, :]
        gt_t = gt_abs[:, t, :, :]

        per_frame.append(_auc_single(pred_t, gt_t))

    return torch.tensor(per_frame)


def compute_all_metrics(pred_abs: torch.Tensor, gt_abs: torch.Tensor):
    """
    Compute all evaluation metrics
    """

    return {
        "mpjpe": mpjpe(pred_abs, gt_abs),
        "pa_mpjpe": pa_mpjpe(pred_abs, gt_abs),
        "auc": auc(pred_abs, gt_abs),
    }