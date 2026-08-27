# JQ-Graph

Reproducible research code for the manuscript *Camera-Space 3D Hand Pose Estimation for Monocular RGB Image Sequences*.

This repository implements **Joint Query Graph Network (JQ-Graph)**, a camera-space 3D hand pose estimation framework for monocular RGB image sequences. JQ-Graph combines a Metric3Dv2-pretrained DINOv2 ViT-Small visual backbone, joint-query decoding, canonical camera-space mapping, and unified spatiotemporal graph reasoning with static skeletal priors and dynamic adjacency modeling.

The repository also includes training and evaluation code for comparison models, ablation variants, transfer experiments, dataset split utilities, and scripts for reproducing paper figures.

## Repository layout

- `main.py`: main entry point for JQ-Graph training and ablation experiments.
- `main_Comparison.py`: entry point for comparison-model experiments.
- `main_Transfer.py`: entry point for few-shot transfer experiments on HO-3D and InterHand2.6M.
- `tiny_finetune_entry.py`: shared fine-tuning entry used by transfer experiments.
- `train_compare.py`: training entry for comparison baselines.
- `requirements.txt`: Python dependency list.
- `modules/JQGraph/`: implementation of the proposed JQ-Graph model.
- `modules/configs/`: model, dataset, split, and hand-pose configuration files.
- `modules/configs/dataset/`: dataset preprocessing, extraction, and fixed-split utilities.
- `modules/hamer/`: HaMeR-related comparison code and configurations.
- `modules/handmesh/`: CMR/HandMesh comparison code and utilities.
- `modules/MeshGraphormer/`: MeshGraphormer comparison code.
- `modules/NVF/`: Neural Voting Field comparison code.
- `modules/WiLoR/`: WiLoR comparison code.
- `FIG/`: scripts for regenerating manuscript figures from processed result files.
- `weight/`: local directory for model checkpoints and pretrained weights.

## Installation

Python 3.10 is recommended.

Using Conda:

```bash
conda create -n jqgraph python=3.10
conda activate jqgraph
pip install -r requirements.txt
```

Using venv on Windows:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Some comparison models require additional optional dependencies, such as `detectron2`, `manopth`, `mmcv`/`mmengine`, `torch-geometric`, `xformers`, `pyrender`, `openmesh`, or `psbody-mesh`. Install these dependencies only when running the corresponding model.

## Data

This project uses the following public hand-pose datasets:

- DexYCB: <https://dex-ycb.github.io/>
- InterHand2.6M: <https://mks0601.github.io/InterHand2.6M/>
- HO-3D: <https://github.com/shreyashampali/ho3d>

Users should download the original datasets from their official sources and follow the corresponding licenses and terms of use.

## Weights and results

The pretrained backbone weights, trained checkpoints, ablation model weights, benchmark model weights, model configuration files, processed experimental data, trajectory comparison results, and spreadsheet files used for visualization and performance analysis are archived on Zenodo:
https://doi.org/10.5281/zenodo.22126448


After downloading the Zenodo archive, place the required checkpoints and result files in the expected project directories before running training, evaluation, or figure-generation scripts.

## Configuration

The main hand-pose configuration files are located under:

```bash
modules/configs/hand_pose/
```

The dataset split and preprocessing utilities are located under:

```bash
modules/configs/dataset/
```

The main training entry uses the DexYCB configuration by default:

```bash
modules/configs/hand_pose/dexycb_handpose.py
```

Ablation modes can be selected in `main.py` by modifying `ACTIVE_ABLATION_MODE`.

Available ablation modes include:

- `jq_graph`
- `dynamic_adjacency`
- `static_multi_subgraph`
- `tokentojoint`
- `static_multi_subgraph_dynamic_adjacency`
- `static_multi_subgraph_dynamic_adjacency_tokentojoint`

## Reproduce the study

Run commands from the repository root.

Train or evaluate the proposed JQ-Graph model:

```bash
python main.py
```

Run a comparison-model experiment:

```bash
python main_Comparison.py
```

The active comparison model can be selected in `main_Comparison.py` by modifying `ACTIVE_COMPARISON_MODEL`.

Available comparison models include:

- `hamer`
- `handmesh`
- `MeshGraphormer`
- `NVF`
- `WiLoR`

Run transfer experiments on HO-3D or InterHand2.6M:

```bash
python main_Transfer.py
```

The target transfer dataset and model can be selected in `main_Transfer.py` by modifying `ACTIVE_TRANSFER_DATASET` and `ACTIVE_TRANSFER_MODEL`.

Supported transfer datasets:

- `ho3d`
- `interhand`

Supported transfer models:

- `JQGraph`
- `hamer`
- `handmesh`
- `MeshGraphormer`
- `NVF`
- `WiLoR`

## Regenerate paper figures

The figure-generation scripts are provided under `FIG/`.

Generate the sample-size and frame-length analysis figures:

```bash
python FIG/sample_frame.py
```

Generate the 64-frame trajectory comparison figure:

```bash
python FIG/64_frames_of_continuous_trajectory.py
```

The required processed result files and spreadsheets are provided in the Zenodo archive.

## Quick validation

To verify that the repository can be imported correctly, run:

```bash
python -m compileall -q main.py main_Comparison.py main_Transfer.py tiny_finetune_entry.py train_compare.py modules FIG
```

You can also test the main model import with:

```bash
python -c "from modules.JQGraph.mono.model.model_pipelines.HandPose3D import HandPose3D; print('JQ-Graph imports OK')"
```

## Data and Code Availability

The source code, baseline implementations, model configuration files, experimental settings, analysis scripts, figure-generation scripts, and links to the datasets used in this study are publicly available at:  
https://github.com/flipped-o/JQ-Graph/tree/master.

The accompanying resources required to reproduce the reported experiments are archived in Zenodo:  
https://doi.org/10.5281/zenodo.22126448.

The Zenodo repository contains pretrained backbone weights, task-specific trained checkpoints, ablation model weights, benchmark model weights, and processed experimental data for figure generation.

Dataset links provided in this repository remain subject to the original data providers' terms of use. Users should cite the corresponding datasets and original sources when reusing these data.

## License

The source code is released under the MIT License; see `LICENSE`.

The pretrained weights, trained checkpoints, processed data, and third-party dataset-derived materials are distributed for research reproduction and verification. Third-party datasets remain governed by their original licenses and terms of use.
