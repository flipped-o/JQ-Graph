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
        type="TinyHandSingleFrameDataset",
        dataset="ho3d",
        root_dir=r"/hy-tmp/ho3d_tiny",
        split="train",
        train=True,
        max_samples=2000,
        target_size=(256, 256),
        target_focal=1000.0,
        bbox_rescale_factor=2.0,
        z_sign=-1.0,
        seed=42,
    ),
    val=dict(
        type="TinyHandSingleFrameDataset",
        dataset="ho3d",
        root_dir=r"/hy-tmp/ho3d_tiny",
        split="evaluation",
        train=False,
        max_samples=2000,
        target_size=(256, 256),
        target_focal=1000.0,
        bbox_rescale_factor=2.0,
        z_sign=-1.0,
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

load_from = r"/tmp/pycharm_project_676/08011511_dexycb_hamer_single_frame_DexYCB_single_data20000_bs8_lr0.0001/best_model.pth"
allow_pretrained = True
use_backbone_pretrained = False

runner = dict(type="EpochBasedRunner", max_epochs=200)
evaluation = dict(online_eval=False)
checkpoint_config = dict(by_epoch=True, interval=5)

early_stopping = dict(enabled=True, patience=10, min_delta=0.0005)

log_interval = 200
eval_interval = 1
use_tensorboard = True
seed = 42
