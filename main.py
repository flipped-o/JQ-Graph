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

from modules.JQGraph.mono.utils.logger import setup_logger
from modules.JQGraph.mono.scripts.train_hand_worker import main_worker
from modules.JQGraph.mono.utils.ablation_profiles import METRIC_DEPTH_CHECKPOINT, apply_ablation_profile
from modules.JQGraph.mono.utils.comparison_profiles import get_comparison_profile


# ===================== 消融实验切换区 =====================

# 训练前只改这里的模式名，不再通过命令行切换消融实验。
# 可选值：
#   jq_graph                                      完整模型
#   dynamic_adjacency                             关掉静态多子图，只保留动态图
#   static_multi_subgraph                         保留静态多子图，关掉动态图
#   tokentojoint                                  直接走 token-to-joint，不走图分支
#   static_multi_subgraph_dynamic_adjacency       同时消掉静态多子图和动态邻接
#   static_multi_subgraph_dynamic_adjacency_tokentojoint
#
ACTIVE_ABLATION_MODE = 'jq_graph'

# ===================== 主入口实验切换区 =====================
ACTIVE_EXPERIMENT = 'main'

# 可选值：hamer, handmesh, MeshGraphormer, NVF, WiLoR
ACTIVE_COMPARISON_MODEL = 'hamer'


def parse_args():
    parser = argparse.ArgumentParser(description='Train HandPose3D')
    project_root = osp.dirname(osp.abspath(__file__))
    default_config = osp.join(project_root, 'modules', 'configs', 'hand_pose', 'dexycb_handpose.py')
    parser.add_argument('config', nargs='?', default=default_config, help='train config file path')
    parser.add_argument('--show-dir', help='directory to save logs and models')
    parser.add_argument('--load-from', help='pretrained checkpoint path')
    parser.add_argument('--resume-from', help='resume from checkpoint')
    parser.add_argument('--node_rank', type=int, default=0)
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--nnodes', type=int, default=1)
    parser.add_argument('--options', nargs='+', action=DictAction, help='override config options')
    parser.add_argument('--launcher', choices=['None', 'pytorch', 'slurm', 'mpi'], default='None')
    parser.add_argument('--experiment', choices=['main', 'comparison'], default=ACTIVE_EXPERIMENT)
    parser.add_argument(
        '--comparison-model',
        choices=['hamer', 'handmesh', 'MeshGraphormer', 'NVF', 'WiLoR'],
        default=ACTIVE_COMPARISON_MODEL,
    )
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    project_root = osp.dirname(osp.abspath(__file__))
    cfg = Config.fromfile(args.config)
    if args.options:
        cfg.merge_from_dict(args.options)

    cfg.experiment = args.experiment
    cfg.comparison = dict(cfg.get('comparison', {}), name=args.comparison_model)

    if args.experiment == 'main':
        cfg.ablation = dict(cfg.get('ablation', {}), mode=ACTIVE_ABLATION_MODE)
        profile = apply_ablation_profile(cfg, project_root)
        cfg.model.type = 'HandPose3D'
        cfg.load_from = str(METRIC_DEPTH_CHECKPOINT)
        experiment_name = profile['display_name']
        checkpoint_name = profile['checkpoint_name']
        output_weights = cfg.load_from
    else:
        profile = get_comparison_profile(args.comparison_model)
        cfg.model.type = 'ComparisonHandPose3D'
        cfg.comparison = dict(cfg.get('comparison', {}), name=args.comparison_model)

        # MeshGraphormer 内部有稀疏矩阵乘法，CUDA float16 不支持，所以只对它关闭 fp16。
        if args.comparison_model == 'MeshGraphormer':
            cfg.fp16 = False

        cfg.experiment_name = profile['display_name']
        cfg.checkpoint_name = profile['checkpoint_name']
        cfg.ablation_checkpoint = str(profile['checkpoint_path'])
        cfg.load_from = str(profile['checkpoint_path'])
        experiment_name = profile['display_name']
        checkpoint_name = profile['checkpoint_name']
        output_weights = cfg.load_from

    if args.load_from and args.experiment != 'main':
        cfg.load_from = args.load_from
    elif args.experiment == 'main':
        args.load_from = None

    print('\nTraining starting')
    print(f"Experiment:      {args.experiment}")
    print(f"Model:           {experiment_name}")
    print(f"Checkpoint name: {checkpoint_name}")
    print(f"Output weights:  {cfg.get('load_from', output_weights)}")

    timestamp = time.strftime('%m%d%H%M', time.localtime())
    dataset_name = cfg.data.train.type.replace('SequenceDataset', '').replace('Dataset', '')
    config_name = profile['display_name'].replace(' ', '_')
    if args.show_dir is None:
        train_data_num = cfg.data.train.get('train_samples', 0)
        cfg.show_dir = osp.join(
            project_root,
            '/hy-tmp/work_dirs',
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

        mp.spawn(main_worker, nprocs=num_gpus, args=(cfg, args))
    else:
        main_worker(0, cfg, args)


if __name__ == '__main__':
    main()
