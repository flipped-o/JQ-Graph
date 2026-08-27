import argparse
import inspect
import os
import os.path as osp
import time
from collections import namedtuple

import numpy as np

# Compatibility patch for old chumpy on Python 3.11.
if not hasattr(inspect, "getargspec"):
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def getargspec(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec

# Compatibility patch for ocdld chumpy on newer NumPy.
_numpy_aliases = {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "unicode": str,
    "long": int,
}

for name, value in _numpy_aliases.items():
    if name not in np.__dict__:
        setattr(np, name, value)

try:
    from mmengine.config import Config, DictAction
except ImportError:
    from mmcv.utils import Config, DictAction

from hamer.compare.train_worker import main_worker


def parse_args():
    parser = argparse.ArgumentParser(description="Train HaMeR on single-frame DexYCB camera coordinates")
    parser.add_argument(
        "config",
        nargs="?",
        default="hamer/configs_compare/dexycb_hamer_single_frame.py",
        help="train config file path",
    )
    parser.add_argument("--show-dir", help="directory to save logs and models")
    parser.add_argument("--load-from", help="HaMeR checkpoint path")
    parser.add_argument("--options", nargs="+", action=DictAction, help="override config options")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.options:
        cfg.merge_from_dict(args.options)

    timestamp = time.strftime("%m%d%H%M", time.localtime())
    config_name = osp.splitext(osp.basename(args.config))[0]
    if args.show_dir is None:
        cfg.show_dir = osp.join(
            "/hy-tmp/work_dirs/",
            f"{timestamp}_{config_name}_DexYCB_single_data{cfg.data.train.get('max_samples', 0)}_"
            f"bs{cfg.batchsize_per_gpu}_lr{cfg.optimizer.lr}",
        )
    else:
        cfg.show_dir = args.show_dir
    os.makedirs(cfg.show_dir, exist_ok=True)
    cfg.dump(osp.join(cfg.show_dir, osp.basename(args.config)))

    cfg.setdefault("seed", 42)
    cfg.setdefault("use_tensorboard", True)
    cfg.setdefault("eval_interval", 1)
    cfg.setdefault("log_interval", 200)
    main_worker(cfg, args)


if __name__ == "__main__":
    main()