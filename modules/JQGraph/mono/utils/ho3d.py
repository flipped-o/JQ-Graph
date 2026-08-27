import json
import pickle
import shutil
from pathlib import Path
from collections import Counter

import numpy as np


SRC_ROOT = Path(r"F:\dataset\ho3d_v3\train")
SRC_CALIB = Path(r"F:\dataset\ho3d_v3\calibration")
# 当前训练/读取使用的新 HO3D 小数据集目录。
OUT_ROOT = Path(r"F:\dataset\dataset\ho3d_tiny")

SPLIT_SIZE = 16000
GROUP_SIZE = 8
MIN_PKL_SIZE = 2048

REQUIRED = {
    "handBeta": (10,),
    "handTrans": (3,),
    "handPose": (48,),
    "handJoints3D": (21, 3),
    "camMat": (3, 3),
}


def valid_pkl(pkl_path):
    if not pkl_path.exists():
        return False, "missing_pkl"
    if pkl_path.stat().st_size < MIN_PKL_SIZE:
        return False, "small_pkl"

    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
    except Exception:
        return False, "load_error"

    for k, shape in REQUIRED.items():
        if k not in data:
            return False, f"missing_{k}"
        arr = np.asarray(data[k])
        if arr.shape != shape:
            return False, f"bad_shape_{k}_{arr.shape}"
        if not np.isfinite(arr.astype(np.float64)).all():
            return False, f"nonfinite_{k}"

    return True, "ok"


def collect_seq(seq_dir):
    rgb_dir = seq_dir / "rgb"
    meta_dir = seq_dir / "meta"

    pairs = []
    rejects = Counter()

    for img in sorted(rgb_dir.glob("*.jpg"), key=lambda x: x.name):
        pkl = meta_dir / f"{img.stem}.pkl"
        ok, reason = valid_pkl(pkl)
        if ok:
            pairs.append((img, pkl))
        else:
            rejects[reason] += 1

    usable = (len(pairs) // GROUP_SIZE) * GROUP_SIZE
    return pairs[:usable], rejects


def build_plan():
    seqs = []
    reject_all = Counter()

    for seq in sorted([p for p in SRC_ROOT.iterdir() if p.is_dir()], key=lambda x: x.name):
        pairs, rejects = collect_seq(seq)
        reject_all.update(rejects)
        print(seq.name, "valid:", len(pairs), "reject:", dict(rejects))

        if len(pairs) > 0:
            seqs.append((seq.name, pairs))

    plan = {"train": [], "evaluation": []}
    idx = 0

    for split in ["train", "evaluation"]:
        need = SPLIT_SIZE

        while need > 0 and idx < len(seqs):
            seq_name, pairs = seqs[idx]
            take = min(need, len(pairs))
            take = (take // GROUP_SIZE) * GROUP_SIZE

            if take > 0:
                plan[split].append((seq_name, pairs[:take]))
                need -= take

            idx += 1

        if need != 0:
            raise RuntimeError(f"{split} 不足 {SPLIT_SIZE} 帧，还缺 {need}")

    train_seq = {x[0] for x in plan["train"]}
    eval_seq = {x[0] for x in plan["evaluation"]}
    overlap = train_seq & eval_seq

    if overlap:
        raise RuntimeError(f"train/evaluation 序列重叠: {overlap}")

    return plan, reject_all


def clean_out():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for name in ["train", "evaluation", "calibration"]:
        p = OUT_ROOT / name
        if p.exists():
            shutil.rmtree(p)

    for p in OUT_ROOT.glob("*.json"):
        p.unlink()

    for p in OUT_ROOT.glob("selected_*_frames.txt"):
        p.unlink()


def copy_split(split, items):
    selected = []

    for seq_name, pairs in items:
        out_rgb = OUT_ROOT / split / seq_name / "rgb"
        out_meta = OUT_ROOT / split / seq_name / "meta"
        out_rgb.mkdir(parents=True, exist_ok=True)
        out_meta.mkdir(parents=True, exist_ok=True)

        for i, (img, pkl) in enumerate(pairs):
            shutil.copy2(img, out_rgb / img.name)
            shutil.copy2(pkl, out_meta / pkl.name)
            selected.append(f"{seq_name}/rgb/{img.name}")

            if len(selected) % 2000 == 0:
                print(split, len(selected), "/", SPLIT_SIZE)

    with open(OUT_ROOT / f"selected_{split}_frames.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(selected) + "\n")

    return selected


def check_split(split):
    split_root = OUT_ROOT / split
    imgs = sorted(split_root.glob("*/rgb/*.jpg"), key=lambda x: (x.parts[-3], x.name))
    pkls = sorted(split_root.glob("*/meta/*.pkl"), key=lambda x: (x.parts[-3], x.name))

    bad = []
    shape_counter = Counter()

    for img in imgs:
        pkl = img.parent.parent / "meta" / f"{img.stem}.pkl"
        ok, reason = valid_pkl(pkl)

        with open(pkl, "rb") as f:
            data = pickle.load(f)

        shape_counter[tuple(np.asarray(data["handJoints3D"]).shape)] += 1

        if not ok:
            bad.append((str(pkl), reason))

    selected = [
        x.strip()
        for x in open(OUT_ROOT / f"selected_{split}_frames.txt", encoding="utf-8").read().splitlines()
        if x.strip()
    ]

    folders = sorted({p.parts[-3] for p in imgs})

    return {
        "split": split,
        "num_images": len(imgs),
        "num_pkl": len(pkls),
        "num_selected": len(selected),
        "folders": folders,
        "bad_label_count": len(bad),
        "handJoints3D_shape_counts": {str(k): v for k, v in shape_counter.items()},
        "bad_examples": bad[:20],
    }


def main():
    plan, rejects = build_plan()

    clean_out()

    selected_train = copy_split("train", plan["train"])
    selected_eval = copy_split("evaluation", plan["evaluation"])

    if SRC_CALIB.exists():
        shutil.copytree(SRC_CALIB, OUT_ROOT / "calibration")

    train_info = check_split("train")
    eval_info = check_split("evaluation")

    train_seq = [x[0] for x in plan["train"]]
    eval_seq = [x[0] for x in plan["evaluation"]]

    summary = {
        "source": str(SRC_ROOT),
        "output": str(OUT_ROOT),
        "split_size": SPLIT_SIZE,
        "group_size": GROUP_SIZE,
        "min_pkl_size": MIN_PKL_SIZE,
        "rejected": dict(rejects),
        "train_sequences": train_seq,
        "evaluation_sequences": eval_seq,
        "sequence_overlap": sorted(set(train_seq) & set(eval_seq)),
        "train_first_last": [selected_train[0], selected_train[-1]],
        "evaluation_first_last": [selected_eval[0], selected_eval[-1]],
        "train_check": train_info,
        "evaluation_check": eval_info,
    }

    with open(OUT_ROOT / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(OUT_ROOT / "label_integrity_train.json", "w", encoding="utf-8") as f:
        json.dump(train_info, f, ensure_ascii=False, indent=2)

    with open(OUT_ROOT / "label_integrity_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_info, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
