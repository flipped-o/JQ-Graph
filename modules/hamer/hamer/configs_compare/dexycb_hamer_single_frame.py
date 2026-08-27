_base_ = []

model = dict(
    type="HaMeRSingleFrame",
)

hamer_model_config = "hamer/configs_compare/hamer_vit_transformer_model.yaml"

data_basic = dict(
    depth_range=(0.1, 3),
    clip_depth_range=(0.1, 3),
    crop_size=(256, 256),
)

data = dict(
    train=dict(
        type="DexYCBSingleFrameDataset",
        root_dir="/hy-tmp/dexycb",
        intrinsics_dir="/hy-tmp/dexycb/calibration/intrinsics",
        train=True,
        val_split=0.1,
        max_samples=20000,
        target_size=(256, 256),
        target_focal=1000.0,
        bbox_rescale_factor=2.0,
        seed=42,
    ),
    val=dict(
        type="DexYCBSingleFrameDataset",
        root_dir="/hy-tmp/dexycb",
        intrinsics_dir="/hy-tmp/dexycb/calibration/intrinsics",
        train=False,
        val_split=0.1,
        max_samples=5000,
        target_size=(256, 256),
        target_focal=1000.0,
        bbox_rescale_factor=2.0,
        seed=42,
    ),
)

losses = dict(
    pose_loss=[
        dict(
            type="HandPose3DCameraLoss",
            lambda_pose=1.0,
            lambda_root=0.5,
            lambda_bone=0.2,
            lambda_angle=0.01,
            lambda_smooth=0.0,
            lambda_2d=0.002,
        )
    ]
)

batchsize_per_gpu = 8
thread_per_gpu = 4

optimizer = dict(
    type="AdamW",
    lr=1e-4,
    backbone_lr=1e-5,
    head_lr=1e-4,
    weight_decay=0.01,
    min_lr_ratio=0.001,
)

fp16 = True

# Train this comparison with backbone pretraining only.
# This still does not load the full HaMeR checkpoint.
load_from = None
allow_pretrained = False
use_backbone_pretrained = True

runner = dict(type="EpochBasedRunner", max_epochs=200)
evaluation = dict(online_eval=False)
checkpoint_config = dict(by_epoch=True, interval=5)

early_stopping = dict(enabled=True, patience=5, min_delta=0.0005)

log_interval = 200
eval_interval = 1
use_tensorboard = True
seed = 42
