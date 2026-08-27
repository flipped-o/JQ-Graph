import argparse
import os
import os.path as osp
import time

import torch
import torch.multiprocessing as mp

try:
    from mmcv.utils import Config, DictAction
except ImportError:
    from mmengine import Config, DictAction

from modules.JQGraph.mono.scripts import train_hand_worker
from modules.JQGraph.mono.utils.logger import setup_logger
from modules.JQGraph.mono.utils.ablation_profiles import (
    JQGRAPH_TRANSFER_CHECKPOINT,
    apply_ablation_profile,
)
from modules.JQGraph.mono.utils.comparison_profiles import get_comparison_profile


def patch_full_checkpoint_loader():
    def _load_pretrained(self, weight_path):
        if weight_path is None:
            return
        try:
            state_dict = torch.load(weight_path, map_location="cpu")
        except Exception as e:
            print(f"Failed to load checkpoint {weight_path}: {e}")
            return

        if isinstance(state_dict, dict):
            if "model" in state_dict:
                state_dict = state_dict["model"]
            elif "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]

        model_state = self.state_dict()
        compatible = {
            k: v
            for k, v in state_dict.items()
            if k in model_state and tuple(model_state[k].shape) == tuple(v.shape)
        }
        if compatible:
            result = self.load_state_dict(compatible, strict=False)
            print(
                f"Loaded fine-tune checkpoint: compatible={len(compatible)}, "
                f"missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}"
            )
            return

        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith('depth_model.encoder.'):
                encoder_state[k.replace('depth_model.encoder.', '')] = v
            elif k.startswith('backbone.'):
                encoder_state[k.replace('backbone.', '')] = v
            elif k.startswith('encoder.'):
                encoder_state[k.replace('encoder.', '')] = v
        result = self.encoder.load_state_dict(encoder_state, strict=False)
        print(
            f"Loaded encoder checkpoint fallback: compatible={len(encoder_state)}, "
            f"missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}"
        )

    train_hand_worker.HandPose3D._load_pretrained = _load_pretrained


def clean_tiny_dataset_cfg(data_cfg):
    for key in [
        'intrinsics_dir',
        'camera_name_to_sn',
        'split_file',
        'val_split',
    ]:
        data_cfg.pop(key, None)


def checkpoint_architecture(weight_path):
    state_dict = torch.load(weight_path, map_location="cpu")
    if isinstance(state_dict, dict):
        state_dict = state_dict.get(
            "model",
            state_dict.get("model_state_dict", state_dict.get("state_dict", state_dict)),
        )
    keys = [k[7:] if k.startswith('module.') else k for k in state_dict.keys()]
    arch = {}
    if any(k.startswith('token_to_joint.pool_norm') or k.startswith('token_to_joint.joint_mapper') for k in keys):
        arch['token_mode'] = 'pool_mlp'
    elif any(k.startswith('token_to_joint.cross_attn') or k.startswith('token_to_joint.joint_query') for k in keys):
        arch['token_mode'] = 'attention'

    if any('context_prior' in k or 'context_modulate' in k for k in keys):
        arch['mix_mode'] = 'context'
    elif any(k.startswith('pose_3d.cont_gcn') for k in keys):
        arch['mix_mode'] = 'gcn'
    return arch


def parse_args(default_config):
    parser = argparse.ArgumentParser(description='Fine-tune HandPose3D on tiny datasets')
    parser.add_argument('config', nargs='?', default=default_config, help='train config file path')
    parser.add_argument('--show-dir', help='directory to save logs and models')
    parser.add_argument('--load-from', help='pretrained checkpoint path')
    parser.add_argument('--resume-from', help='resume from checkpoint')
    parser.add_argument('--experiment', choices=['main', 'comparison'], default='main')
    parser.add_argument('--comparison-model', choices=['hamer', 'handmesh', 'MeshGraphormer', 'NVF', 'WiLoR'], default='hamer')
    parser.add_argument('--ablation-mode', choices=[
        'jq_graph',
        'dynamic_adjacency',
        'static_multi_subgraph',
        'static_multi_subgraph_dynamic_adjacency',
        'static_multi_subgraph_dynamic_adjacency_tokentojoint',
        'tokentojoint',
    ])
    parser.add_argument('--use-ablation-checkpoint', action='store_true')
    parser.add_argument('--node_rank', type=int, default=0)
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--nnodes', type=int, default=1)
    parser.add_argument('--options', nargs='+', action=DictAction, help='override config options')
    parser.add_argument('--launcher', choices=['None', 'pytorch', 'slurm', 'mpi'], default='None')
    return parser.parse_args()


def run(default_config, dataset_cls):
    args = parse_args(default_config)
    cfg = Config.fromfile(args.config)
    if args.options:
        cfg.merge_from_dict(args.options)

    project_root = osp.dirname(osp.abspath(__file__))
    cfg.experiment = args.experiment

    if args.experiment == 'main':
        if args.ablation_mode:
            cfg.ablation = dict(cfg.get('ablation', {}), mode=args.ablation_mode)
        if args.use_ablation_checkpoint:
            cfg.use_ablation_checkpoint = True
        apply_ablation_profile(cfg, project_root)
        cfg.load_from = str(JQGRAPH_TRANSFER_CHECKPOINT)
        cfg.require_pretrained_checkpoint = True
        cfg.require_full_pretrained_checkpoint = True
        if not osp.isfile(cfg.load_from):
            raise FileNotFoundError(f'JQGraph 迁移微调权重不存在: {cfg.load_from}')
        checkpoint_arch = checkpoint_architecture(cfg.load_from)
        if 'token_mode' in checkpoint_arch:
            cfg.ablation.token_mode = checkpoint_arch['token_mode']
            cfg.model.token_mode = checkpoint_arch['token_mode']
        if 'mix_mode' in checkpoint_arch:
            cfg.ablation.mix_mode = checkpoint_arch['mix_mode']
            cfg.model.mix_mode = checkpoint_arch['mix_mode']
        args.load_from = None
        experiment_name = cfg.experiment_name
        checkpoint_name = JQGRAPH_TRANSFER_CHECKPOINT.name
        output_weights = cfg.load_from
    else:
        profile = get_comparison_profile(args.comparison_model)
        cfg.model.type = 'ComparisonHandPose3D'
        cfg.comparison = dict(cfg.get('comparison', {}), name=args.comparison_model)

        if args.comparison_model == 'MeshGraphormer':
            cfg.fp16 = False

        cfg.experiment_name = profile['display_name']
        cfg.checkpoint_name = profile['checkpoint_name']
        cfg.load_from = str(profile['checkpoint_path'])
        experiment_name = profile['display_name']
        checkpoint_name = profile['checkpoint_name']
        output_weights = cfg.load_from

    # 必须放在 apply_ablation_profile 之后，防止被覆盖回 DexYCBFixedSplitDataset。
    cfg.data.train.type = dataset_cls.__name__
    cfg.data.val.type = dataset_cls.__name__
    clean_tiny_dataset_cfg(cfg.data.train)
    clean_tiny_dataset_cfg(cfg.data.val)

    print('\nTraining starting')
    print(f"Experiment:      {args.experiment}")
    print(f"Model:           {experiment_name}")
    print(f"Checkpoint name: {checkpoint_name}")
    print(f"Output weights:  {output_weights}")
    print(f"Train dataset:   {cfg.data.train.type}")
    print(f"Val dataset:     {cfg.data.val.type}")

    timestamp = time.strftime('%m%d%H%M', time.localtime())
    dataset_name = cfg.data.train.type.replace('SequenceDataset', '').replace('Dataset', '')
    config_name = osp.splitext(osp.basename(args.config))[0]

    if args.show_dir is None:
        train_data_num = cfg.data.train.get('train_samples', cfg.data.train.get('max_samples', 0))
        work_root = '/hy-tmp/JQGraph_transfer_work_dirs' if osp.isdir('/hy-tmp') else osp.join(project_root, '/hy-tmp/work_dirs')
        cfg.show_dir = osp.join(
            work_root,
            f'{timestamp}_{config_name}_{dataset_name}_data{train_data_num}_bs{cfg.batchsize_per_gpu}_lr{cfg.optimizer.lr}'
        )
    else:
        cfg.show_dir = args.show_dir

    os.makedirs(cfg.show_dir, exist_ok=True)
    cfg.dump(osp.join(cfg.show_dir, osp.basename(args.config)))

    cfg.setdefault('seed', 42)
    cfg.setdefault('use_tensorboard', True)
    cfg.setdefault('eval_interval', 1)
    cfg.setdefault('log_interval', 200)

    if not hasattr(cfg, 'dist_params'):
        cfg.dist_params = {}
    cfg.dist_params.setdefault('backend', 'nccl')
    cfg.dist_params.setdefault('dist_url', 'tcp://127.0.0.1:29500')
    cfg.dist_params.setdefault('world_size', 1)
    cfg.dist_params.setdefault('global_rank', 0)
    cfg.dist_params.setdefault('local_rank', 0)
    cfg.dist_params.setdefault('node_rank', 0)

    if args.launcher == 'None':
        cfg.distributed = False
    else:
        cfg.distributed = True
        cfg.launcher = args.launcher

    if cfg.distributed:
        num_gpus = torch.cuda.device_count()
        world_size = num_gpus * args.nnodes
        global_rank = args.node_rank * num_gpus + args.local_rank
        cfg.dist_params.world_size = world_size
        cfg.dist_params.global_rank = global_rank
        cfg.dist_params.local_rank = args.local_rank
        cfg.dist_params.node_rank = args.node_rank
        cfg.dist_params.num_gpus_per_node = num_gpus

        if cfg.dist_params.dist_url == 'env://':
            setup_logger.warning('Using env://, ensure MASTER_ADDR and MASTER_PORT are set.')

        mp.spawn(train_hand_worker.main_worker, nprocs=num_gpus, args=(cfg, args))
    else:
        train_hand_worker.main_worker(0, cfg, args)
