import numpy as np
import torch


def _last_if_sequence(x):
    return x[:, -1] if x.dim() == 4 else x


def mpjpe(pred_abs: torch.Tensor, gt_abs: torch.Tensor):
    """Absolute MPJPE in the original camera coordinate system, without root alignment."""
    pred_abs = _last_if_sequence(pred_abs)
    gt_abs = _last_if_sequence(gt_abs)
    diff = pred_abs - gt_abs
    return torch.norm(diff * 1000.0, dim=-1).mean().item()


def pa_mpjpe(pred_abs: torch.Tensor, gt_abs: torch.Tensor):
    pred_abs = _last_if_sequence(pred_abs) * 1000.0
    gt_abs = _last_if_sequence(gt_abs) * 1000.0
    pred_c = pred_abs - pred_abs.mean(dim=1, keepdim=True)
    gt_c = gt_abs - gt_abs.mean(dim=1, keepdim=True)

    errors = []
    for pred, gt in zip(pred_c, gt_c):
        h = pred.T @ gt
        u, _, vt = torch.linalg.svd(h)
        r = u @ vt
        if torch.det(r) < 0:
            vt[-1, :] *= -1
            r = u @ vt
        aligned_rot = pred @ r
        scale = torch.trace(aligned_rot.T @ gt) / torch.trace(aligned_rot.T @ aligned_rot).clamp(min=1e-8)
        aligned = scale * aligned_rot
        errors.append(torch.norm(aligned - gt, dim=-1).mean().item())
    return sum(errors) / max(len(errors), 1)


def auc(pred_abs: torch.Tensor, gt_abs: torch.Tensor, thresholds=None, step=1.0, max_threshold=50.0):
    pred_abs = _last_if_sequence(pred_abs)
    gt_abs = _last_if_sequence(gt_abs)
    if thresholds is None:
        thresholds = np.arange(0, max_threshold + step, step)
    diff = torch.norm((pred_abs - gt_abs) * 1000.0, dim=-1)
    acc = []
    for threshold in thresholds:
        correct = (diff <= threshold).float().mean(dim=1)
        acc.append(correct.mean().item())
    try:
        area = np.trapz(acc, thresholds)
    except AttributeError:
        area = np.trapezoid(acc, thresholds)
    return area / max_threshold
