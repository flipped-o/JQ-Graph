# HaMeR From-Scratch Comparison

This copy is configured for a fair architecture comparison:

- `load_from = None`
- `allow_pretrained = False`
- no official `hamer.ckpt`
- no separate ViT backbone pretrained weight
- any accidental `MODEL.BACKBONE.PRETRAINED_WEIGHTS` entry is ignored
- same single-frame DexYCB protocol, loss, and metrics as the comparison code

## Still Required

The following files are still required because they are model definitions or MANO constants, not learned comparison checkpoints:

- `MANO_RIGHT.pkl`
- `mano_mean_params.npz`

They are referenced by:

```text
hamer/configs_compare/hamer_vit_transformer_model.yaml
```

## Not Required

For this from-scratch setting, you do not need:

- `hamer.ckpt`
- `vitpose_backbone.pth`
- ViT/MAE/DINO backbone pretrained weights
- `metric_depth_vit_small_800k.pth`

If you later want to run an official-checkpoint baseline, set `allow_pretrained=True` and `load_from` to the official `hamer.ckpt` path.
