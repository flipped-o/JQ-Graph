import os

_base_ = [
    '../_base_/default_runtime.py',
]

model = dict(
    type='HandPose3D',
    backbone=dict(
        type='vit_small_reg',
        prefix='backbones.',
        img_size=518,
        patch_size=14,
        num_register_tokens=4,
    ),
    sequence_length=8,
    token_mode='attention',
    graph_mode='graph',
    mix_mode='context',
    use_dynamic_adjacency=True,
    gcn_layers=1,
    load_strategy='auto',
)

data_basic = dict(
    canonical_space=dict(focal_length=1000.0),
    depth_range=(0.1, 3),
    depth_normalize=(0.1, 3),
    crop_size=(518, 518),
    clip_depth_range=(0.1, 3),
)

DEXYCB_SPLIT_ROOT = os.path.join('/hy-tmp/dataset/dexycb')
DEXYCB_TRAIN_SPLIT_FILE = os.path.join(DEXYCB_SPLIT_ROOT, 'selected_train_frames.txt')
DEXYCB_VAL_SPLIT_FILE = os.path.join(DEXYCB_SPLIT_ROOT, 'selected_val_frames.txt')

data = dict(
    train=dict(
        type='DexYCBFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/dexycb',
        intrinsics_dir=r'/hy-tmp/dataset/dexycb/calibration/intrinsics',
        sequence_length=8,
        frame_interval=8,
        train=True,
        split_file=DEXYCB_TRAIN_SPLIT_FILE,
        max_samples=20000,
        target_size=(518, 518),
        target_focal=1000.0,
    ),
    val=dict(
        type='DexYCBFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/dexycb',
        intrinsics_dir=r'/hy-tmp/dataset/dexycb/calibration/intrinsics',
        sequence_length=8,
        frame_interval=8,
        train=False,
        split_file=DEXYCB_VAL_SPLIT_FILE,
        max_samples=5000,
        target_size=(518, 518),
        target_focal=1000.0,
    )
)

losses = dict(
    pose_loss=[
        dict(
            type='HandPose3DLoss',
            lambda_pose=1.0,
            lambda_root=0.5,
            lambda_bone=0.2,
            lambda_angle=0.01,
            lambda_smooth=0.01,
            lambda_2d=0.002,
        )
    ]
)

batchsize_per_gpu = 8
thread_per_gpu = 4

optimizer = dict(
    type='AdamW',
    lr=1e-4,
    backbone_lr=1e-5,
    head_lr=1e-4,
    weight_decay=0.01,
    min_lr_ratio=0.001
)

fp16 = True
load_from = os.path.join('/hy-tmp/weight', 'metric_depth_vit_small_800k.pth')
use_ablation_checkpoint = False
ablation_checkpoint = None

runner = dict(type='EpochBasedRunner', max_epochs=100)
evaluation = dict(online_eval=False)
checkpoint_config = dict(by_epoch=True, interval=5)

early_stopping = dict(enabled=True, patience=10, min_delta=0.0005)

log_interval = 200
eval_interval = 1
use_tensorboard = True
seed = 42

ablation = dict(mode='jq_graph')
use_ablation_checkpoint = False
ablation_checkpoint = None