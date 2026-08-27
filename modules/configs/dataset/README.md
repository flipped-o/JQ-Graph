# Fixed dataset split scripts

## Scripts

- `generate_dexycb_fixed_split.py`: generate DexYCB fixed split JSON files
- `extract_dexycb_fixed_split.py`: copy DexYCB samples into a fixed physical subset
- `extract_ho3d_tiny_fixed_split.py`: copy HO3D samples into `ho3d_tiny`
- `extract_interhand_tiny_fixed_split.py`: copy InterHand samples into `interhand2.6m_tiny`

## Shared helpers

- `fixed_split_paths.py`: shared split file paths
- `split_manifest.py`: shared manifest read/write helpers
- `dexycb_fixed_split_dataset.py`: DexYCB dataset reader that consumes a fixed split
- `ho3d_fixed_split_dataset.py`: HO3D dataset reader that consumes a fixed split
- `interhand_fixed_split_dataset.py`: InterHand dataset reader that consumes a fixed split

The split JSON files live under `splits/` and are read directly by the dataset
classes during training.
