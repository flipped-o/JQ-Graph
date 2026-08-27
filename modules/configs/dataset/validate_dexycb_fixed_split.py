import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.configs.dataset.fixed_split_paths import (
    DEXYCB_TRAIN_SIZES,
    DEXYCB_VAL_SIZE,
    DEXYCB_SPLIT_ROOT,
    dexycb_reserved_split_file,
    dexycb_train_split_file,
    dexycb_val_split_file,
)
from modules.configs.dataset.split_manifest import load_split_manifest


def _load_keys(split_file):
    manifest = load_split_manifest(split_file)
    if manifest is None:
        raise FileNotFoundError(f'固定 split 文件不存在: {split_file}')

    items = manifest.get('items', [])
    keys = [item['key'] for item in items]
    unique_keys = set(keys)
    if len(unique_keys) != len(keys):
        raise RuntimeError(f'split 文件包含重复 key: {split_file}')
    return keys


def _overlap(a, b):
    return sorted(set(a).intersection(b))


def validate_dexycb_fixed_splits(train_sizes=DEXYCB_TRAIN_SIZES, val_size=DEXYCB_VAL_SIZE, split_root=DEXYCB_SPLIT_ROOT):
    split_root = Path(split_root)
    reserved_keys = _load_keys(dexycb_reserved_split_file())
    val_keys = _load_keys(dexycb_val_split_file(val_size))
    train_key_lists = {
        int(train_size): _load_keys(dexycb_train_split_file(train_size, val_size))
        for train_size in train_sizes
    }

    reserved_set = set(reserved_keys)
    val_set = set(val_keys)
    train_sets = {train_size: set(keys) for train_size, keys in train_key_lists.items()}

    overlaps = {
        'reserved_val': _overlap(reserved_set, val_set),
        'reserved_train': {
            train_size: _overlap(reserved_set, train_set)
            for train_size, train_set in train_sets.items()
        },
        'val_train': {
            train_size: _overlap(val_set, train_set)
            for train_size, train_set in train_sets.items()
        },
    }

    errors = []
    if overlaps['reserved_val']:
        errors.append(f"reserved_trajectory 和 val_5000 有交集: {overlaps['reserved_val'][:5]}")
    for train_size, overlap_keys in overlaps['reserved_train'].items():
        if overlap_keys:
            errors.append(f"reserved_trajectory 和 train_{train_size}_val_{val_size} 有交集: {overlap_keys[:5]}")
    for train_size, overlap_keys in overlaps['val_train'].items():
        if overlap_keys:
            errors.append(f"val_{val_size} 和 train_{train_size}_val_{val_size} 有交集: {overlap_keys[:5]}")

    sorted_train_sizes = sorted(train_key_lists)
    nesting_errors = []
    for smaller, larger in zip(sorted_train_sizes, sorted_train_sizes[1:]):
        smaller_keys = train_key_lists[smaller]
        larger_keys = train_key_lists[larger]
        if smaller_keys != larger_keys[: len(smaller_keys)]:
            nesting_errors.append(
                f"train_{smaller}_val_{val_size} 不是 train_{larger}_val_{val_size} 的前缀子集"
            )

    if nesting_errors:
        errors.extend(nesting_errors)

    if errors:
        raise RuntimeError('DexYCB split 校验失败:\n- ' + '\n- '.join(errors))

    return {
        'split_root': str(split_root),
        'reserved_count': len(reserved_keys),
        'val_count': len(val_keys),
        'train_counts': {str(train_size): len(keys) for train_size, keys in train_key_lists.items()},
        'overlaps': overlaps,
        'nesting': 'ok',
    }


def main():
    parser = argparse.ArgumentParser(description='Validate DexYCB fixed split files')
    parser.add_argument('--val-size', type=int, default=DEXYCB_VAL_SIZE)
    parser.add_argument('--train-sizes', nargs='+', type=int, default=list(DEXYCB_TRAIN_SIZES))
    parser.add_argument('--split-root', default=str(DEXYCB_SPLIT_ROOT))
    args = parser.parse_args()

    report = validate_dexycb_fixed_splits(
        train_sizes=tuple(args.train_sizes),
        val_size=args.val_size,
        split_root=args.split_root,
    )
    print(report)


if __name__ == '__main__':
    main()
