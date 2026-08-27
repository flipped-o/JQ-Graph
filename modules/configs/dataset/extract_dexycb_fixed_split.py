import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.configs.dataset.fixed_split_paths import (
    DEXYCB_DEFAULT_TRAIN_SIZE,
    DEXYCB_VAL_SIZE,
    dexycb_reserved_split_file,
    dexycb_train_split_file,
    dexycb_val_split_file,
)
from modules.configs.dataset.split_manifest import load_split_manifest


# 这里只做 DexYCB 的“按固定 split 复制数据”。
# 训练时仍然可以直接读取 split 文件；这个脚本用于生成物理上的小数据集副本。
def copy_split(root_dir, split_file, split_name, output_root):
    manifest = load_split_manifest(split_file)
    if manifest is None:
        raise FileNotFoundError(f"固定 split 文件不存在: {split_file}")

    items = manifest.get("items", [])
    if not items:
        raise RuntimeError(f"{split_name} 没有可复制的样本: {split_file}")

    root_dir = Path(root_dir)
    output_root = Path(output_root)
    out_split_root = output_root / split_name
    if out_split_root.exists():
        shutil.rmtree(out_split_root)
    out_split_root.mkdir(parents=True, exist_ok=True)

    selected_lines = []
    for idx, item in enumerate(items):
        folder = Path(item["folder"])
        if folder.is_absolute():
            rel_folder = folder.relative_to(root_dir)
        else:
            rel_folder = folder

        for frame_id in item["frame_ids"]:
            frame_id = int(frame_id)
            src_img = root_dir / rel_folder / f"color_{frame_id:06d}.jpg"
            src_label = root_dir / rel_folder / f"labels_{frame_id:06d}.npz"
            if not src_img.exists():
                raise FileNotFoundError(f"缺少图片: {src_img}")
            if not src_label.exists():
                raise FileNotFoundError(f"缺少标注: {src_label}")

            dst_dir = out_split_root / rel_folder
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_img, dst_dir / src_img.name)
            shutil.copy2(src_label, dst_dir / src_label.name)
            selected_lines.append(f"{rel_folder.as_posix()}/{src_img.name}")

        if (idx + 1) % 200 == 0:
            print(split_name, idx + 1, "/", len(items))

    with open(output_root / f"selected_{split_name}_frames.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(selected_lines) + "\n")

    return {
        "split": split_name,
        "split_file": str(split_file),
        "num_sequences": len(items),
        "num_files": len(selected_lines),
        "first": selected_lines[:5],
        "last": selected_lines[-5:],
    }


def main():
    parser = argparse.ArgumentParser(description="Copy DexYCB data according to fixed split files")
    parser.add_argument("--dexycb-root", default=r"F:\dataset\dexycb\dexycb")
    parser.add_argument("--output-root", default=r"F:\dataset\dataset\dexycb")
    parser.add_argument("--train-size", type=int, default=DEXYCB_DEFAULT_TRAIN_SIZE)
    parser.add_argument("--val-size", type=int, default=DEXYCB_VAL_SIZE)
    args = parser.parse_args()

    root_dir = Path(args.dexycb_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if (root_dir / "calibration").exists():
        dst_calib = output_root / "calibration"
        if dst_calib.exists():
            shutil.rmtree(dst_calib)
        shutil.copytree(root_dir / "calibration", dst_calib)

    train_info = copy_split(
        root_dir=root_dir,
        split_file=dexycb_train_split_file(args.train_size, args.val_size),
        split_name="train",
        output_root=output_root,
    )
    val_info = copy_split(
        root_dir=root_dir,
        split_file=dexycb_val_split_file(args.val_size),
        split_name="val",
        output_root=output_root,
    )

    reserved_path = dexycb_reserved_split_file()
    reserved_info = None
    if reserved_path.is_file():
        reserved_info = copy_split(
            root_dir=root_dir,
            split_file=reserved_path,
            split_name="reserved_trajectory",
            output_root=output_root,
        )

    summary = {
        "source_root": str(root_dir),
        "output_root": str(output_root),
        "train": train_info,
        "val": val_info,
        "reserved": reserved_info,
    }
    with open(output_root / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
