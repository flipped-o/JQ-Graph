from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = PROJECT_ROOT / "modules" / "configs" / "dataset"
SPLIT_ROOT = DATASET_ROOT / "splits"

DEXYCB_SPLIT_ROOT = SPLIT_ROOT / "dexycb"
HO3D_SPLIT_ROOT = SPLIT_ROOT / "ho3d"
INTERHAND_SPLIT_ROOT = SPLIT_ROOT / "interhand"

DEXYCB_TRAIN_SIZES = (1000, 5000, 10000, 20000, 30000, 50000)
DEXYCB_VAL_SIZE = 5000
DEXYCB_RESERVED_NAME = "reserved_trajectory.json"
DEXYCB_DEFAULT_TRAIN_SIZE = 20000


def dexycb_train_split_file(train_size, val_size=DEXYCB_VAL_SIZE):
    return DEXYCB_SPLIT_ROOT / f"train_{int(train_size)}_val_{int(val_size)}.json"


def dexycb_val_split_file(val_size=DEXYCB_VAL_SIZE):
    return DEXYCB_SPLIT_ROOT / f"val_{int(val_size)}.json"


def dexycb_reserved_split_file():
    return DEXYCB_SPLIT_ROOT / DEXYCB_RESERVED_NAME


def ho3d_split_file(split_name):
    return HO3D_SPLIT_ROOT / f"{split_name}.json"


def interhand_split_file(split_name):
    return INTERHAND_SPLIT_ROOT / f"{split_name}.json"

