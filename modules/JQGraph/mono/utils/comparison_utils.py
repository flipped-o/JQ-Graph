import random

import cv2
import numpy as np

from .canonical_transform import color_jitter, cutout


def make_image_augment_params():
    return {
        "do_color_jitter": random.random() < 0.8,
        "do_blur": random.random() < 0.3,
        "do_noise": random.random() < 0.5,
        "do_cutout": random.random() < 0.5,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.05,
        "blur_ksize": random.choice([3, 5, 7]),
        "blur_sigma": random.uniform(0.5, 1.5),
        "noise_std": random.uniform(0.01, 0.05),
        "cutout_max_h": 60,
        "cutout_max_w": 60,
        "cutout_n_holes": random.randint(1, 2),
    }


def apply_image_augment(image, augment_params):
    if augment_params is None:
        return image

    out = image
    if augment_params["do_color_jitter"]:
        out = color_jitter(
            out,
            brightness=augment_params["brightness"],
            contrast=augment_params["contrast"],
            saturation=augment_params["saturation"],
            hue=augment_params["hue"],
        )
    if augment_params["do_blur"]:
        out = cv2.GaussianBlur(out, (augment_params["blur_ksize"], augment_params["blur_ksize"]), augment_params["blur_sigma"])
    if augment_params["do_noise"]:
        noise = np.random.randn(*out.shape).astype(np.float32) * augment_params["noise_std"] * 255.0
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if augment_params["do_cutout"]:
        out = cutout(
            out,
            max_h=augment_params["cutout_max_h"],
            max_w=augment_params["cutout_max_w"],
            n_holes=augment_params["cutout_n_holes"],
        )
    return out


def project_points(points_3d, intrinsics):
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    z = np.clip(points_3d[:, 2], 1e-6, None)
    u = fx * points_3d[:, 0] / z + cx
    v = fy * points_3d[:, 1] / z + cy
    return np.stack([u, v], axis=1).astype(np.float32)


def bbox_from_keypoints(points_2d, valid_mask, width, height):
    visible = points_2d[valid_mask]
    if len(visible) < 2:
        return np.array([width * 0.5, height * 0.5], dtype=np.float32), float(max(width, height))

    x1, y1 = visible.min(axis=0)
    x2, y2 = visible.max(axis=0)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    size = float(max(x2 - x1, y2 - y1, 1.0))
    return center, size


def make_intrinsics_matrix(intrinsics):
    fx, fy, cx, cy = [float(x) for x in intrinsics]
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
