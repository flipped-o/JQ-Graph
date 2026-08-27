# Compare With HaMeR Hand Mesh

This project is a HaMeR-based comparison variant for DexYCB single-frame 3D hand pose training.

## What Changed

- Uses the same random train/validation split style as the original DexYCB sequence dataset.
- Uses single frames instead of sequence samples.
- Keeps image appearance augmentation.
- Does not apply canonical camera normalization to ground-truth 3D joints.
- Computes loss and evaluation directly in the original camera coordinate system.
- Keeps `lambda_2d`; reprojection loss uses each sample's original camera intrinsics.
- Keeps training hyperparameters close to the provided configuration.
- Does not include transfer-learning-specific freezing logic.

## Main Entry

```bash
python train_compare.py hamer/configs_compare/dexycb_hamer_single_frame.py
```

## Required Files

Update paths in `hamer/configs_compare/dexycb_hamer_single_frame.py` and
`hamer/configs_compare/hamer_vit_transformer_model.yaml` before training.

Required HaMeR assets:

- `MANO_RIGHT.pkl`
- `mano_mean_params.npz`
- `vitpose_backbone.pth`

This comparison uses `vitpose_backbone.pth` to initialize only the ViT backbone.
It does not load the official full HaMeR checkpoint `hamer.ckpt`.

## New Files

- `train_compare.py`
- `hamer/compare/single_frame_dataset.py`
- `hamer/compare/model.py`
- `hamer/compare/losses.py`
- `hamer/compare/metrics.py`
- `hamer/compare/train_worker.py`
- `hamer/configs_compare/dexycb_hamer_single_frame.py`
- `hamer/configs_compare/hamer_vit_transformer_model.yaml`
