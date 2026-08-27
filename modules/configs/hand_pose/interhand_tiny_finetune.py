import os
PROJECT_ROOT = r'F:\Mechanical_arm\Ablation\JQ_Graph_260823_3'
INTERHAND_SPLIT_ROOT = os.path.join(PROJECT_ROOT, 'modules', 'configs', 'dataset', 'splits', 'interhand')
ACTIVE_INTERHAND_TRAIN_SPLIT = os.path.join(INTERHAND_SPLIT_ROOT, 'train.json')
ACTIVE_INTERHAND_VAL_SPLIT = os.path.join(INTERHAND_SPLIT_ROOT, 'val.json')

_base_ = ['./dexycb_handpose.py']

if not os.path.isfile(ACTIVE_INTERHAND_TRAIN_SPLIT):
    ACTIVE_INTERHAND_TRAIN_SPLIT = None
if not os.path.isfile(ACTIVE_INTERHAND_VAL_SPLIT):
    ACTIVE_INTERHAND_VAL_SPLIT = None

data = dict(
    train=dict(
        type='InterHandFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/interhand2.6m_tiny',
        split='train',
        sequence_length=8,
        frame_interval=8,
        train=True,
        train_samples=2000,
        max_samples=2000,
        split_file=str(ACTIVE_INTERHAND_TRAIN_SPLIT) if ACTIVE_INTERHAND_TRAIN_SPLIT else None,
        target_size=(518, 518),
        target_focal=1000.0,
    ),
    val=dict(
        type='InterHandFixedSplitDataset',
        root_dir=r'/hy-tmp/dataset/interhand2.6m_tiny',
        split='evaluation',
        sequence_length=8,
        frame_interval=8,
        train=False,
        train_samples=2000,
        max_samples=2000,
        split_file=str(ACTIVE_INTERHAND_VAL_SPLIT) if ACTIVE_INTERHAND_VAL_SPLIT else None,
        target_size=(518, 518),
        target_focal=1000.0,
    )
)

ablation = dict(mode='jq_graph')
use_ablation_checkpoint = False
ablation_checkpoint = None
