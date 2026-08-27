import cv2
import numpy as np
import torch
import random


def color_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05):
    """
    色彩抖动（输入：0-255 uint8 RGB）
    注意：该函数内部对每个通道独立操作，不改变图像几何结构
    """
    image = image.astype(np.float32) / 255.0

    # 亮度
    delta = random.uniform(-brightness, brightness)
    image = image + delta

    # 对比度
    alpha_c = random.uniform(1 - contrast, 1 + contrast)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = image * alpha_c + (1 - alpha_c) * gray[:, :, np.newaxis]

    # 饱和度
    alpha_s = random.uniform(1 - saturation, 1 + saturation)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image = image * alpha_s + (1 - alpha_s) * gray[:, :, np.newaxis]

    # 色相
    delta_h = random.uniform(-hue, hue)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0] + delta_h * 179) % 180
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    return image


def cutout(image, max_h=60, max_w=60, n_holes=1):
    """
    随机遮挡（输入：0-255 uint8 RGB）
    """
    h, w = image.shape[:2]
    img = image.copy()
    for _ in range(n_holes):
        hole_h = random.randint(10, max_h)
        hole_w = random.randint(10, max_w)
        y = random.randint(0, max(0, h - hole_h))
        x = random.randint(0, max(0, w - hole_w))
        img[y:y + hole_h, x:x + hole_w] = 0
    return img


# ==================== 【新增】序列级统一增强参数生成函数（核心修改） ====================
def generate_sequence_augment_params(
    color_jitter_prob=0.5,    # 色彩抖动开启概率：50%
    blur_prob=0.5,             # 高斯模糊开启概率：50%
    noise_prob=0.5,            # 高斯噪声开启概率：50%
    cutout_prob=0.5,           # 随机遮挡开启概率：50%（按你的建议修改）
    # 增强强度参数（和原代码保持一致）
    brightness=0.2,
    contrast=0.2,
    saturation=0.2,
    hue=0.05,
    blur_ksize=5,
    blur_sigma=1.0,
    noise_std=0.03,
    cutout_max_h=60,
    cutout_max_w=60,
    cutout_n_holes=1,
):
    """
    为整个视频序列生成**统一的增强参数**，保证序列内所有帧的增强完全一致
    每个增强项独立按设定概率随机开启/关闭
    """
    augment_params = {
        # 各增强项的开启开关（按概率随机）
        "do_color_jitter": random.random() < color_jitter_prob,
        "do_blur": random.random() < blur_prob,
        "do_noise": random.random() < noise_prob,
        "do_cutout": random.random() < cutout_prob,
        # 增强强度参数（预先生成，全序列统一）
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "hue": hue,
        "blur_ksize": blur_ksize,
        "blur_sigma": blur_sigma,
        "noise_std": noise_std,
        "cutout_max_h": cutout_max_h,
        "cutout_max_w": cutout_max_w,
        "cutout_n_holes": cutout_n_holes,
    }
    return augment_params


def canonical_transform(
    image,
    keypoints_3d,
    cam_in,
    target_size=(518, 518),
    target_focal=1000.0,
    is_train=True,
    augment_params=None,
):
    """
    将任意分辨率的图像和3D关键点转换到规范空间（518×518，f=1000）
    优化：增强逻辑完全兼容序列级统一参数，不改变几何结构
    """
    h, w = image.shape[:2]
    fx, fy, cx, cy = cam_in
    target_h, target_w = target_size

    # 1. 等比缩放
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 2. 居中填充黑边
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    image_padded = cv2.copyMakeBorder(
        image_resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )

    # ---------- 序列级统一数据增强（仅训练时，参数由外部统一生成） ----------
    if is_train and augment_params is not None:
        # 色彩抖动
        if augment_params['do_color_jitter']:
            image_padded = color_jitter(
                image_padded,
                brightness=augment_params['brightness'],
                contrast=augment_params['contrast'],
                saturation=augment_params['saturation'],
                hue=augment_params['hue']
            )
        # 高斯模糊
        if augment_params['do_blur']:
            ksize = augment_params['blur_ksize']
            sigma = augment_params['blur_sigma']
            image_padded = cv2.GaussianBlur(image_padded, (ksize, ksize), sigma)
        # 高斯噪声
        if augment_params['do_noise']:
            noise_std = augment_params['noise_std'] * 255
            noise = np.random.randn(*image_padded.shape).astype(np.float32) * noise_std
            image_padded = np.clip(image_padded.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # 随机遮挡
        if augment_params['do_cutout']:
            image_padded = cutout(
                image_padded,
                max_h=augment_params['cutout_max_h'],
                max_w=augment_params['cutout_max_w'],
                n_holes=augment_params['cutout_n_holes']
            )

    # 3. 内参同步更新（几何不变，增强不影响）
    fx_s = fx * scale
    fy_s = fy * scale
    cx_s = cx * scale + pad_left
    cy_s = cy * scale + pad_top

    # 4. 3D关键点转换到规范空间
    X, Y, Z = keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2]
    eps = 1e-6
    Z = np.clip(Z, a_min=0.1, a_max=3.0)

    u = fx * X / (Z + eps) + cx
    v = fy * Y / (Z + eps) + cy
    u_scaled = u * scale + pad_left
    v_scaled = v * scale + pad_top

    f_avg = (fx + fy) * 0.5
    Z_canon = Z * (target_focal / f_avg)
    X_canon = (u_scaled - cx_s) * Z_canon / target_focal
    Y_canon = (v_scaled - cy_s) * Z_canon / target_focal
    keypoints_canon = np.stack([X_canon, Y_canon, Z_canon], axis=1)

    # 5. 图像归一化（DINOv2 官方预处理）
    image_padded = image_padded.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    image_norm = (image_padded - mean) / std
    image_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).float()

    # 6. 变换参数记录
    transform_info = {
        "scale": scale,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "fx_original": fx,
        "fy_original": fy,
        "cx_original": cx,
        "cy_original": cy,
        "target_focal": target_focal,
        "f_avg": f_avg
    }

    keypoints_canon = np.nan_to_num(keypoints_canon, nan=0.0, posinf=10.0, neginf=-10.0)
    return image_tensor, torch.from_numpy(keypoints_canon).float(), transform_info


def inverse_canonical_transform(
        norm_keypoints: torch.Tensor,
        transform_info: dict,
) -> torch.Tensor:
    """
    规范空间3D关键点逆变换回原始相机坐标系
    """
    scale = transform_info['scale']
    pad_left = transform_info['pad_left']
    pad_top = transform_info['pad_top']
    fx_orig = transform_info['fx_original']
    fy_orig = transform_info['fy_original']
    cx_orig = transform_info['cx_original']
    cy_orig = transform_info['cy_original']
    target_focal = transform_info['target_focal']
    f_avg = transform_info['f_avg']

    cx_pad = cx_orig * scale + pad_left
    cy_pad = cy_orig * scale + pad_top

    orig_dim = norm_keypoints.dim()
    if orig_dim == 3:
        norm_keypoints = norm_keypoints.unsqueeze(1)  # (B, 1, J, 3)

    B, T, J, _ = norm_keypoints.shape
    eps = 1e-8

    X_c, Y_c, Z_c = norm_keypoints[..., 0], norm_keypoints[..., 1], norm_keypoints[..., 2]

    u_crop = X_c * target_focal / (Z_c + eps) + cx_pad
    v_crop = Y_c * target_focal / (Z_c + eps) + cy_pad

    u_orig = (u_crop - pad_left) / scale
    v_orig = (v_crop - pad_top) / scale

    Z_orig = Z_c * (f_avg / target_focal)

    X_orig = (u_orig - cx_orig) * Z_orig / fx_orig
    Y_orig = (v_orig - cy_orig) * Z_orig / fy_orig

    keypoints_orig = torch.stack([X_orig, Y_orig, Z_orig], dim=-1)
    if orig_dim == 3:
        keypoints_orig = keypoints_orig.squeeze(1)

    keypoints_orig = torch.nan_to_num(keypoints_orig, nan=0.0, posinf=10.0, neginf=-10.0)
    return keypoints_orig