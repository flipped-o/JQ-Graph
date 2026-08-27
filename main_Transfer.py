import argparse
import os.path as osp
import sys

from modules.JQGraph.mono.utils.tiny_finetune_data import HO3DTinySequenceDataset, InterHandTinySequenceDataset
from tiny_finetune_entry import run


# 直接改这里就能切换迁移数据集与迁移模型。
# dataset: ho3d / interhand
# model: JQGraph / hamer / handmesh / MeshGraphormer / NVF / WiLoR

ACTIVE_TRANSFER_DATASET = 'interhand'
ACTIVE_TRANSFER_MODEL = 'JQGraph'


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset', choices=['ho3d', 'interhand'], default=ACTIVE_TRANSFER_DATASET)
    parser.add_argument('--model', choices=['JQGraph', 'hamer', 'handmesh', 'MeshGraphormer', 'NVF', 'WiLoR'], default=ACTIVE_TRANSFER_MODEL)
    # 兼容旧写法：如果你以前传 --experiment/--comparison-model，这里仍然能识别。
    parser.add_argument('--experiment', choices=['main', 'comparison'])
    parser.add_argument('--comparison-model', choices=['hamer', 'handmesh', 'MeshGraphormer', 'NVF', 'WiLoR'])
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    if args.experiment:
        experiment = args.experiment
        comparison_model = args.comparison_model or 'hamer'
        active_model = 'JQGraph' if experiment == 'main' else comparison_model
    else:
        active_model = args.model
        experiment = 'main' if active_model == 'JQGraph' else 'comparison'
        comparison_model = active_model if experiment == 'comparison' else 'hamer'

    project_root = osp.dirname(osp.abspath(__file__))
    if args.dataset == 'ho3d':
        default_config = osp.join(project_root, 'modules/configs/hand_pose/ho3d_tiny_finetune.py')
        dataset_cls = HO3DTinySequenceDataset
    else:
        default_config = osp.join(project_root, 'modules/configs/hand_pose/interhand_tiny_finetune.py')
        dataset_cls = InterHandTinySequenceDataset

    if '--experiment' not in sys.argv:
        sys.argv.extend(['--experiment', experiment])
    if experiment == 'comparison' and '--comparison-model' not in sys.argv:
        sys.argv.extend(['--comparison-model', comparison_model])

    print('\nTransfer starting')
    print(f"Dataset:         {args.dataset}")
    print(f"Transfer model:  {active_model}")
    print(f"Experiment:      {experiment}")

    run(default_config, dataset_cls)


if __name__ == '__main__':
    main()
