# MeshGraphormer DexYCB Baseline

This project keeps the MeshGraphormer hand model as the comparison method and uses your DexYCB data loading, camera-space loss, and camera-space metrics.

## Kept From MeshGraphormer

- HRNet-W64 image backbone.
- Three-stage Graphormer hand encoder.
- MANO hand mesh layer and MANO downsampling graph matrices.
- Optional original MeshGraphormer hand checkpoint loading.

## Changed For Your Comparison

- DexYCB is read as single frames with the same random 90/10 train/val split style as your other reproduced projects.
- No camera canonicalization is applied.
- Loss and evaluation run in the original camera coordinate system.
- Renderer/AzureML/demo code is not used in training.

## Required Files

Place these files before running if you want the original pretraining behavior:

- `/hy-tmp/_DATA/data/mano/MANO_RIGHT.pkl`
- `models/hrnet/hrnetv2_w64_imagenet_pretrained.pth`
- optional: `models/graphormer_release/graphormer_hand_state_dict.bin`

The HRNet yaml file is no longer required. If it is absent, the code builds the HRNet-W64 structure from built-in settings and still loads `hrnetv2_w64_imagenet_pretrained.pth`.

## Run

```bash
python main.py
```

The default config is `configs/dexycb_meshgraphormer_baseline.py`.

## Extra Python Dependencies

MeshGraphormer needs manopth. If it is missing, install it with:

`ash
pip install git+https://github.com/hassony2/manopth.git
` 

This project also includes sitecustomize.py to make old chumpy/MANO files work under newer Python and NumPy versions.

