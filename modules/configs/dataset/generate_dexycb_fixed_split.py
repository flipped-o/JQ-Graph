import argparse
import glob
import os
import random
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.configs.dataset.fixed_split_paths import (
    DEXYCB_DEFAULT_TRAIN_SIZE,
    DEXYCB_TRAIN_SIZES,
    DEXYCB_VAL_SIZE,
    DEXYCB_SPLIT_ROOT,
    dexycb_reserved_split_file,
    dexycb_train_split_file,
    dexycb_val_split_file,
)
from modules.configs.dataset.split_manifest import build_sequence_key, save_split_manifest
from modules.configs.dataset.validate_dexycb_fixed_split import validate_dexycb_fixed_splits


# 这里只负责 DexYCB 的固定 split 生成；训练时直接读取这些 JSON。
def load_intrinsics(intrinsics_dir):
    intrinsics = {}
    for file_path in glob.glob(os.path.join(intrinsics_dir, '*.yml')):
        basename = os.path.basename(file_path)
        sn = basename.split('_')[0]
        with open(file_path, encoding='utf-8') as f:
            data = yaml.load(f, Loader=yaml.FullLoader)
        color = data['color']
        intrinsics[sn] = (color['fx'], color['fy'], color['ppx'], color['ppy'])
    return intrinsics


def build_dexycb_candidates(root_dir, intrinsics_dir, sequence_length=8, frame_interval=8, camera_name_to_sn=None):
    root_dir = Path(root_dir)
    camera_name_to_sn = camera_name_to_sn or {}
    intrinsics = load_intrinsics(intrinsics_dir)

    label_files = glob.glob(str(root_dir / '**' / 'labels_*.npz'), recursive=True)
    folder_to_frames = {}
    for label_path in label_files:
        label_path = Path(label_path)
        folder = label_path.parent
        cam_name = folder.name
        fid = int(label_path.stem.split('_')[1])
        img_path = folder / f'color_{fid:06d}.jpg'
        if img_path.exists():
            folder_to_frames.setdefault(folder, []).append((cam_name, img_path, label_path, fid))

    all_sequences = []
    reserved_sequences = []
    reserved_folder = root_dir / '20200709-subject-01' / '20200709_141754' / '836212060125'

    for folder, frames in folder_to_frames.items():
        if len(frames) < sequence_length:
            continue
        cam_name = frames[0][0]
        sn = camera_name_to_sn.get(cam_name, cam_name)
        if sn not in intrinsics:
            continue

        frames.sort(key=lambda x: x[3])
        for start in range(0, len(frames) - sequence_length + 1, frame_interval):
            seq = frames[start:start + sequence_length]
            if not all(os.path.exists(str(p[1])) and os.path.exists(str(p[2])) for p in seq):
                continue
            rel_folder = folder.relative_to(root_dir).as_posix()
            frame_ids = ','.join(f'{p[3]:06d}' for p in seq)
            key = build_sequence_key(rel_folder, frame_ids)
            record = dict(
                key=key,
                cam_name=cam_name,
                folder=rel_folder,
                frame_ids=[int(p[3]) for p in seq],
            )
            all_sequences.append(record)
            if folder == reserved_folder:
                reserved_sequences.append(record)

    return all_sequences, reserved_sequences


def make_dexycb_splits(root_dir, intrinsics_dir, out_root, seed=42, train_sizes=DEXYCB_TRAIN_SIZES, val_size=DEXYCB_VAL_SIZE):
    all_sequences, reserved_sequences = build_dexycb_candidates(root_dir, intrinsics_dir)
    reserved_keys = {item['key'] for item in reserved_sequences}
    usable_sequences = [item for item in all_sequences if item['key'] not in reserved_keys]

    rng = random.Random(seed)
    rng.shuffle(usable_sequences)

    if len(usable_sequences) < val_size + max(train_sizes):
        raise RuntimeError(
            f'DexYCB usable sequences are not enough: {len(usable_sequences)} < {val_size + max(train_sizes)}'
        )

    val_items = usable_sequences[:val_size]
    train_pool = usable_sequences[val_size:]

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    DEXYCB_SPLIT_ROOT.mkdir(parents=True, exist_ok=True)

    save_split_manifest(
        dexycb_reserved_split_file(),
        dict(
            dataset='DexYCB',
            split_name='reserved_trajectory',
            role='reserved',
            sequence_length=8,
            frame_interval=8,
            items=reserved_sequences,
            meta=dict(seed=seed, root_dir=str(root_dir), intrinsics_dir=str(intrinsics_dir)),
        ),
    )

    save_split_manifest(
        dexycb_val_split_file(val_size),
        dict(
            dataset='DexYCB',
            split_name=f'val_{val_size}',
            role='val',
            sequence_length=8,
            frame_interval=8,
            items=val_items,
            meta=dict(seed=seed, root_dir=str(root_dir), intrinsics_dir=str(intrinsics_dir)),
        ),
    )

    for train_size in train_sizes:
        train_items = train_pool[:train_size]
        save_split_manifest(
            dexycb_train_split_file(train_size, val_size),
            dict(
                dataset='DexYCB',
                split_name=f'train_{train_size}_val_{val_size}',
                role='train',
                sequence_length=8,
                frame_interval=8,
                items=train_items,
                meta=dict(seed=seed, root_dir=str(root_dir), intrinsics_dir=str(intrinsics_dir), val_size=val_size),
            ),
        )

    validation_report = validate_dexycb_fixed_splits(
        train_sizes=train_sizes,
        val_size=val_size,
        split_root=DEXYCB_SPLIT_ROOT,
    )

    print(f'Saved fixed DexYCB splits to {DEXYCB_SPLIT_ROOT}')
    print(
        'DexYCB split validation passed: '
        f'reserved={validation_report["reserved_count"]}, '
        f'val={validation_report["val_count"]}, '
        f'train_sizes={validation_report["train_counts"]}'
    )


def main():
    parser = argparse.ArgumentParser(description='Generate fixed DexYCB split files')
    parser.add_argument('--dexycb-root', default=r'F:\dataset\dexycb\dexycb')
    parser.add_argument('--dexycb-intrinsics', default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    intrinsics_dir = args.dexycb_intrinsics or str(Path(args.dexycb_root) / 'calibration' / 'intrinsics')
    make_dexycb_splits(
        root_dir=args.dexycb_root,
        intrinsics_dir=intrinsics_dir,
        out_root=DEXYCB_SPLIT_ROOT,
        seed=args.seed,
    )


if __name__ == '__main__':
    main()
