import numpy as np
import torch


def mpjpe(pred_abs, gt_abs, valid_mask=None):
    error = torch.norm((pred_abs - gt_abs) * 1000.0, dim=-1)
    if valid_mask is not None:
        valid_mask = valid_mask.to(dtype=torch.bool, device=error.device)
        return (error.masked_fill(~valid_mask, 0.0).sum() / valid_mask.sum().clamp(min=1)).item()
    return error.mean().item()


def pa_mpjpe(pred_abs, gt_abs, valid_mask=None):
    pred_abs = pred_abs * 1000.0
    gt_abs = gt_abs * 1000.0
    errors = []
    for i in range(pred_abs.shape[0]):
        if valid_mask is not None:
            mask = valid_mask[i].to(dtype=torch.bool, device=pred_abs.device)
            if mask.sum() < 3:
                continue
            pred = pred_abs[i, mask]
            gt = gt_abs[i, mask]
        else:
            pred = pred_abs[i]
            gt = gt_abs[i]
        pred_c = pred - pred.mean(dim=0, keepdim=True)
        gt_c = gt - gt.mean(dim=0, keepdim=True)
        H = pred_c.T @ gt_c
        U, _, Vt = torch.linalg.svd(H)
        R = U @ Vt
        if torch.det(R) < 0:
            Vt[-1] *= -1
            R = U @ Vt
        pred_r = pred_c @ R
        scale = torch.trace(pred_r.T @ gt_c) / torch.trace(pred_r.T @ pred_r).clamp(min=1e-8)
        errors.append(torch.norm(scale * pred_r - gt_c, dim=-1).mean().item())
    return float(np.mean(errors)) if errors else 0.0


def auc(pred_abs, gt_abs, valid_mask=None, step=1.0, max_threshold=50.0):
    diff = torch.norm((pred_abs - gt_abs) * 1000.0, dim=-1)
    if valid_mask is not None:
        valid_mask = valid_mask.to(dtype=torch.bool, device=diff.device)
    thresholds = np.arange(0, max_threshold + step, step)
    acc = []
    for thr in thresholds:
        correct = diff <= thr
        if valid_mask is not None:
            acc.append(((correct & valid_mask).float().sum() / valid_mask.float().sum().clamp(min=1)).item())
        else:
            acc.append(correct.float().mean().item())
    try:
        area = np.trapz(acc, thresholds)
    except AttributeError:
        area = np.trapezoid(acc, thresholds)
    return float(area / max_threshold)
