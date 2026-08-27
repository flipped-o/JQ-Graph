import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.configs.dataset.fixed_split_paths import interhand_split_file
from modules.configs.dataset.split_manifest import build_sequence_key, save_split_manifest


ROOT = Path(r"F:\dataset\InterHand2.6M 5fps")
OUT_ROOT = Path(r"F:\dataset\dataset\interhand2.6m_tiny")

IMAGE_ROOTS = {
    "train": ROOT / "InterHand2.6M_5fps_batch1" / "images" / "test",
    "evaluation": ROOT / "InterHand2.6M_5fps_batch1" / "images" / "val",
}

ANN_ROOTS = {
    "train": ROOT / "test",
    "evaluation": ROOT / "val",
}

SRC_SPLIT_NAME = {
    "train": "test",
    "evaluation": "val",
}

OUT_PREFIX = {
    "train": "InterHand2.6M_train",
    "evaluation": "InterHand2.6M_evaluation",
}

SPLIT_SIZE = 16000
GROUP_SIZE = 8


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def frame_number(file_name):
    stem = Path(file_name).stem
    digits = "".join(c for c in stem if c.isdigit())
    return int(digits) if digits else 0


def get_right_hand_joints_camera_m(joint_record, camera_record, cam_id):
    world = np.asarray(joint_record["world_coord"], dtype=np.float32)
    right_world = world[:21]
    rot = np.asarray(camera_record["camrot"][str(cam_id)], dtype=np.float32)
    pos = np.asarray(camera_record["campos"][str(cam_id)], dtype=np.float32).reshape(3)
    cam_coord_mm = (rot @ (right_world - pos).T).T
    return (cam_coord_mm / 1000.0).astype(float).tolist()


def filter_nested_by_capture_frame(src_dict, used_pairs):
    out = {}
    for cap, frame_set in used_pairs.items():
        cap = str(cap)
        if cap not in src_dict:
            continue
        out[cap] = {}
        for frame in frame_set:
            frame = str(frame)
            if frame in src_dict[cap]:
                out[cap][frame] = src_dict[cap][frame]
    return out


def process_split(out_split):
    src_split = SRC_SPLIT_NAME[out_split]
    ann_root = ANN_ROOTS[out_split]
    img_root = IMAGE_ROOTS[out_split]
    data = load_json(ann_root / f"InterHand2.6M_{src_split}_data.json")
    joint = load_json(ann_root / f"InterHand2.6M_{src_split}_joint_3d.json")
    camera = load_json(ann_root / f"InterHand2.6M_{src_split}_camera.json")
    mano_path = ann_root / f"InterHand2.6M_{src_split}_MANO_NeuralAnnot.json"
    mano = load_json(mano_path) if mano_path.exists() else {}

    images = data["images"]
    annotations = data["annotations"]
    ann_by_image_id = {ann["image_id"]: ann for ann in annotations}
    candidates = []
    for img in images:
        ann = ann_by_image_id.get(img["id"])
        if ann is None or ann.get("hand_type") != "right":
            continue
        file_name = img["file_name"].replace("\\", "/")
        image_path = img_root / file_name
        if not image_path.exists():
            continue
        cap = str(img["capture"])
        cam = str(img["camera"])
        frame = str(img["frame_idx"])
        if cap not in joint or frame not in joint[cap]:
            continue
        if cap not in camera or cam not in camera[cap]["focal"]:
            continue
        folder = str(Path(file_name).parent).replace("\\", "/")
        candidates.append(
            {
                "image": img,
                "annotation": ann,
                "file_name": file_name,
                "folder": folder,
                "frame_sort": frame_number(file_name),
                "capture": cap,
                "camera": cam,
                "frame": frame,
            }
        )

    grouped = defaultdict(list)
    for item in candidates:
        grouped[item["folder"]].append(item)

    selected = []
    for folder in sorted(grouped.keys()):
        items = sorted(grouped[folder], key=lambda x: (x["frame_sort"], x["file_name"]))
        usable = (len(items) // GROUP_SIZE) * GROUP_SIZE
        items = items[:usable]
        for item in items:
            if len(selected) >= SPLIT_SIZE:
                break
            selected.append(item)
        if len(selected) >= SPLIT_SIZE:
            break
    if len(selected) < SPLIT_SIZE:
        raise RuntimeError(f"{out_split} 不足 {SPLIT_SIZE} 帧，只找到 {len(selected)} 帧")

    out_img_root = OUT_ROOT / "InterHand2.6M_5fps_batch1" / "images" / out_split
    out_ann_root = OUT_ROOT / out_split
    if out_ann_root.exists():
        shutil.rmtree(out_ann_root)
    if out_img_root.exists():
        shutil.rmtree(out_img_root)
    out_ann_root.mkdir(parents=True, exist_ok=True)
    out_img_root.mkdir(parents=True, exist_ok=True)

    selected_lines = []
    new_images = []
    new_annotations = []
    combined = []
    used_capture_frames = defaultdict(set)
    used_capture_cams = defaultdict(set)
    for new_id, item in enumerate(selected):
        src_img = img_root / item["file_name"]
        dst_img = out_img_root / item["file_name"]
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_img, dst_img)

        img = dict(item["image"])
        ann = dict(item["annotation"])
        img["id"] = new_id
        ann["id"] = new_id
        ann["image_id"] = new_id
        ann["hand_type"] = "right"

        cap = item["capture"]
        cam = item["camera"]
        frame = item["frame"]
        joint_record = joint[cap][frame]
        camera_record = camera[cap]
        right_cam_m = get_right_hand_joints_camera_m(joint_record, camera_record, cam)
        world = np.asarray(joint_record["world_coord"], dtype=np.float32)
        right_world_mm = world[:21].astype(float).tolist()
        valid = np.asarray(ann.get("joint_valid", ann.get("right_hand_joint_valid", [1] * 21))).reshape(-1)
        if valid.shape[0] >= 42:
            right_valid = valid[:21].reshape(21, 1).astype(float).tolist()
        else:
            right_valid = valid[:21].reshape(21, 1).astype(float).tolist()
        cam_param = {
            "campos": camera_record["campos"][cam],
            "camrot": camera_record["camrot"][cam],
            "focal": camera_record["focal"][cam],
            "princpt": camera_record["princpt"][cam],
        }
        combined.append(
            {
                "id": new_id,
                "source_split": src_split,
                "output_split": out_split,
                "file_name": item["file_name"],
                "capture": img["capture"],
                "subject": img.get("subject"),
                "seq_name": img.get("seq_name"),
                "camera": cam,
                "frame_idx": img["frame_idx"],
                "bbox": ann.get("bbox"),
                "right_hand_joint_valid": right_valid,
                "right_hand_joints_world_mm": right_world_mm,
                "right_hand_joints_camera_m": right_cam_m,
                "camera_param": cam_param,
            }
        )
        new_images.append(img)
        new_annotations.append(ann)
        selected_lines.append(item["file_name"])
        used_capture_frames[cap].add(frame)
        used_capture_cams[cap].add(cam)
        if (new_id + 1) % 2000 == 0:
            print(out_split, new_id + 1, "/", SPLIT_SIZE)

    out_data = {"images": new_images, "annotations": new_annotations}
    if "categories" in data:
        out_data["categories"] = data["categories"]
    out_camera = {}
    for cap, cams in used_capture_cams.items():
        out_camera[cap] = {
            "campos": {cam: camera[cap]["campos"][cam] for cam in cams},
            "camrot": {cam: camera[cap]["camrot"][cam] for cam in cams},
            "focal": {cam: camera[cap]["focal"][cam] for cam in cams},
            "princpt": {cam: camera[cap]["princpt"][cam] for cam in cams},
        }
    out_joint = filter_nested_by_capture_frame(joint, used_capture_frames)
    out_mano = filter_nested_by_capture_frame(mano, used_capture_frames) if mano else {}
    prefix = OUT_PREFIX[out_split]
    save_json(out_ann_root / f"{prefix}_data.json", out_data)
    save_json(out_ann_root / f"{prefix}_camera.json", out_camera)
    save_json(out_ann_root / f"{prefix}_joint_3d.json", out_joint)
    save_json(out_ann_root / f"{prefix}_MANO_NeuralAnnot.json", out_mano)
    save_json(out_ann_root / f"{prefix}_right_hand_16k_combined.json", combined)
    with open(OUT_ROOT / f"selected_{out_split}_frames.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(selected_lines) + "\n")
    return {
        "split": out_split,
        "source_split": src_split,
        "num_images": len(selected_lines),
        "num_combined": len(combined),
        "first": selected_lines[:5],
        "last": selected_lines[-5:],
    }


def check_split(out_split):
    prefix = OUT_PREFIX[out_split]
    out_ann_root = OUT_ROOT / out_split
    out_img_root = OUT_ROOT / "InterHand2.6M_5fps_batch1" / "images" / out_split
    combined = load_json(out_ann_root / f"{prefix}_right_hand_16k_combined.json")
    selected = [
        x.strip()
        for x in open(OUT_ROOT / f"selected_{out_split}_frames.txt", encoding="utf-8").read().splitlines()
        if x.strip()
    ]
    missing_images = 0
    bad_joints = 0
    bad_cam = 0
    nonfinite = 0
    for rec in combined:
        if not (out_img_root / rec["file_name"]).exists():
            missing_images += 1
        joints = np.asarray(rec["right_hand_joints_camera_m"], dtype=np.float64)
        if joints.shape != (21, 3):
            bad_joints += 1
        elif not np.isfinite(joints).all():
            nonfinite += 1
        cam = rec["camera_param"]
        if (
            len(cam.get("focal", [])) != 2
            or len(cam.get("princpt", [])) != 2
            or len(cam.get("campos", [])) != 3
            or np.asarray(cam.get("camrot", [])).shape != (3, 3)
        ):
            bad_cam += 1
    return {
        "split": out_split,
        "selected_count": len(selected),
        "combined_count": len(combined),
        "selected_matches_combined_order": selected == [r["file_name"] for r in combined],
        "missing_images": missing_images,
        "bad_joints": bad_joints,
        "bad_camera": bad_cam,
        "nonfinite": nonfinite,
    }


def fixed_split_items(out_split):
    prefix = OUT_PREFIX[out_split]
    combined = load_json(OUT_ROOT / out_split / f"{prefix}_right_hand_16k_combined.json")
    by_folder = defaultdict(list)
    for rec in combined:
        rec["file_name"] = rec["file_name"].replace("\\", "/")
        rec["folder"] = str(Path(rec["file_name"]).parent).replace("\\", "/")
        rec["frame_idx"] = int(rec["frame_idx"])
        by_folder[rec["folder"]].append(rec)
    items = []
    for folder in sorted(by_folder):
        seq_records = sorted(by_folder[folder], key=lambda r: (r["frame_idx"], r["file_name"]))
        usable = (len(seq_records) // GROUP_SIZE) * GROUP_SIZE
        for start in range(0, usable, GROUP_SIZE):
            seq = seq_records[start:start + GROUP_SIZE]
            parts = [f"{rec['folder']}:{int(rec['frame_idx']):06d}" for rec in seq]
            key = build_sequence_key(out_split, ",".join(parts))
            items.append(
                {
                    "key": key,
                    "split": out_split,
                    "folder": folder,
                    "frame_ids": [int(rec["frame_idx"]) for rec in seq],
                }
            )
    return items


def save_fixed_splits():
    save_split_manifest(
        interhand_split_file("train"),
        {
            "dataset": "InterHand",
            "split_name": "train",
            "role": "train",
            "sequence_length": GROUP_SIZE,
            "items": fixed_split_items("train"),
            "meta": {"root_dir": str(OUT_ROOT), "source": str(ROOT), "split_size": SPLIT_SIZE},
        },
    )
    save_split_manifest(
        interhand_split_file("val"),
        {
            "dataset": "InterHand",
            "split_name": "val",
            "role": "val",
            "sequence_length": GROUP_SIZE,
            "items": fixed_split_items("evaluation"),
            "meta": {"root_dir": str(OUT_ROOT), "source": str(ROOT), "split_size": SPLIT_SIZE},
        },
    )


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_info = process_split("train")
    eval_info = process_split("evaluation")
    train_check = check_split("train")
    eval_check = check_split("evaluation")
    save_fixed_splits()
    summary = {
        "output": str(OUT_ROOT),
        "split_size": SPLIT_SIZE,
        "group_size": GROUP_SIZE,
        "train": train_info,
        "evaluation": eval_info,
        "train_check": train_check,
        "evaluation_check": eval_check,
        "fixed_split_files": [str(interhand_split_file("train")), str(interhand_split_file("val"))],
    }
    save_json(OUT_ROOT / "selection_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
