from modules.JQGraph.mono.utils.tiny_finetune_data import HO3DTinySequenceDataset
from modules.configs.dataset.fixed_split_paths import ho3d_split_file


class HO3DFixedSplitDataset(HO3DTinySequenceDataset):
    """HO3D tiny dataset using a generated fixed split when available."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("split_file") is None:
            split = kwargs.get("split", "train")
            split_name = "train" if split == "train" else "val"
            split_file = ho3d_split_file(split_name)
            if split_file.is_file():
                kwargs["split_file"] = str(split_file)
        super().__init__(*args, **kwargs)

