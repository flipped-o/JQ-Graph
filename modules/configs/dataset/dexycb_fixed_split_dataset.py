from modules.JQGraph.mono.utils.custom_data import DexYCBSequenceDataset
from modules.configs.dataset.fixed_split_paths import (
    DEXYCB_VAL_SIZE,
    dexycb_train_split_file,
    dexycb_val_split_file,
)


class DexYCBFixedSplitDataset(DexYCBSequenceDataset):
    """DexYCB dataset that always reads a generated fixed split file."""

    def __init__(self, *args, train_size=50000, val_size=DEXYCB_VAL_SIZE, **kwargs):
        train = kwargs.get("train", True)
        if kwargs.get("split_file") is None:
            if train:
                kwargs["split_file"] = str(dexycb_train_split_file(train_size, val_size))
            else:
                kwargs["split_file"] = str(dexycb_val_split_file(val_size))
        super().__init__(*args, **kwargs)

