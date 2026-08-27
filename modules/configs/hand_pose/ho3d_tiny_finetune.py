import os
PROJECT_ROOT = r'F:\Mechanical_arm\Ablation\JQ_Graph_260823_3'
HO3D_SPLIT_ROOT = os.path.join(PROJECT_ROOT, 'modules', 'configs', 'dataset', 'splits', 'ho3d')
ACTIVE_HO3D_TRAIN_SPLIT = os.path.join(HO3D_SPLIT_ROOT, 'train.json')
ACTIVE_HO3D_VAL_SPLIT = os.path.join(HO3D_SPLIT_ROOT, 'val.json')

_base_ = ['./dexycb_handpose.py']

if not os.path.isfile(ACTIVE_HO3D_TRAIN_SPLIT):
    ACTIVE_HO3D_TRAIN_SPLIT = None
if not os.path.isfile(ACTIVE_HO3D_VAL_SPLIT):
    ACTIVE_HO3D_VAL_SPLIT = None

data = dict(
    train=dict(
        type='HO3DFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/ho3d_tiny',
        split='train',
        sequence_length=8,
        frame_interval=8,
        train=True,
        train_samples=2000,
        max_samples=2000,
        split_file=str(ACTIVE_HO3D_TRAIN_SPLIT) if ACTIVE_HO3D_TRAIN_SPLIT else None,
        target_size=(518, 518),
        target_focal=1000.0,
        z_sign=-1.0,
    ),
    val=dict(
        type='HO3DFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/ho3d_tiny',
        split='evaluation',
        sequence_length=8,
        frame_interval=8,
        train=False,
        train_samples=2000,
        max_samples=2000,
        split_file=str(ACTIVE_HO3D_VAL_SPLIT) if ACTIVE_HO3D_VAL_SPLIT else None,
        target_size=(518, 518),
        target_focal=1000.0,
        z_sign=-1.0,
    )
)

ablation = dict(mode='jq_graph')
use_ablation_checkpoint = False
ablation_checkpoint = None
