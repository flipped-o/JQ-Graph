import gc
import inspect
import os
import os.path as osp
from types import SimpleNamespace

import numpy as np
import torch
import torchvision.models as tv_models
from yacs.config import CfgNode as CN

# chumpy 依赖老接口；Python 3.11 已删除 inspect.getargspec。
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# chumpy 依赖 NumPy 旧别名；NumPy 2.x 已删除这些名字。
for _name, _value in {
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "unicode": str,
}.items():
    if not hasattr(np, _name):
        setattr(np, _name, _value)

from src.modeling._mano import MANO, Mesh
from src.modeling.bert import BertConfig, Graphormer
from src.modeling.bert import Graphormer_Hand_Network
from src.modeling.hrnet.config import config as hrnet_config
from src.modeling.hrnet.config import update_config as hrnet_update_config
from src.modeling.hrnet.hrnet_cls_net_gridfeat import get_cls_net_gridfeat


class MeshGraphormerJointBaseline(torch.nn.Module):
    """MeshGraphormer hand model adapted to output 21 camera-space joints."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.project_root = cfg.get("project_root", os.getcwd())
        mg_cfg = cfg.model.meshgraphormer
        self.mg_cfg = mg_cfg
        self.runtime_args = self._build_runtime_args(mg_cfg)

        self.mano_model = MANO(mano_root=self._resolve_path(mg_cfg.get("mano_root", "src/modeling/data")))
        self.mesh_sampler = Mesh(
            filename=self._resolve_path("src/modeling/data/mano_downsampling.npz"),
            device=torch.device("cpu"),
        )
        self.graphormer = self._build_model()

    def _resolve_path(self, fp):
        if fp is None:
            return None
        fp = str(fp)
        if osp.isabs(fp):
            return fp
        return osp.join(self.project_root, fp)

    def _build_runtime_args(self, mg_cfg):
        return SimpleNamespace(
            arch=mg_cfg.get("arch", "hrnet-w64"),
            model_name_or_path=self._resolve_path(
                mg_cfg.get("model_name_or_path", "src/modeling/bert/bert-base-uncased/")
            ),
            config_name=self._resolve_path(mg_cfg.get("config_name", ""))
            if mg_cfg.get("config_name", "")
            else "",
            input_feat_dim=mg_cfg.get("input_feat_dim", "2051,512,128"),
            hidden_feat_dim=mg_cfg.get("hidden_feat_dim", "1024,256,64"),
            which_gcn=mg_cfg.get("which_gcn", "0,0,1"),
            mesh_type=mg_cfg.get("mesh_type", "hand"),
            drop_out=mg_cfg.get("drop_out", 0.1),
            num_hidden_layers=mg_cfg.get("num_hidden_layers", -1),
            hidden_size=mg_cfg.get("hidden_size", -1),
            num_attention_heads=mg_cfg.get("num_attention_heads", -1),
            intermediate_size=mg_cfg.get("intermediate_size", -1),
        )

    def _build_model(self):
        args = self.runtime_args
        input_feat_dim = [int(item) for item in args.input_feat_dim.split(",")]
        hidden_feat_dim = [int(item) for item in args.hidden_feat_dim.split(",")]
        output_feat_dim = input_feat_dim[1:] + [3]
        which_blk_graph = [int(item) for item in args.which_gcn.split(",")]

        trans_encoder = []
        last_config = None
        for i in range(len(output_feat_dim)):
            config = BertConfig.from_pretrained(
                args.config_name if args.config_name else args.model_name_or_path
            )
            config.output_attentions = False
            config.hidden_dropout_prob = args.drop_out
            config.img_feature_dim = input_feat_dim[i]
            config.output_feature_dim = output_feat_dim[i]
            config.hidden_size = hidden_feat_dim[i]
            config.intermediate_size = int(config.hidden_size * 2)
            config.graph_conv = bool(which_blk_graph[i])
            config.mesh_type = args.mesh_type

            for param in ["num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size"]:
                value = getattr(args, param)
                if value > 0:
                    setattr(config, param, value)

            if config.hidden_size % config.num_attention_heads != 0:
                raise ValueError("hidden_size must be divisible by num_attention_heads")

            trans_encoder.append(Graphormer(config=config))
            last_config = config

        backbone = self._build_backbone()
        model = Graphormer_Hand_Network(
            args,
            last_config,
            backbone,
            torch.nn.Sequential(*trans_encoder),
        )

        ckpt = self._resolve_path(self.mg_cfg.get("graphormer_checkpoint", None))
        if self.mg_cfg.get("load_graphormer_checkpoint", False) and ckpt and osp.isfile(ckpt):
            state_dict = torch.load(ckpt, map_location="cpu")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(
                f"Loaded MeshGraphormer checkpoint from {ckpt}; "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            )
            del state_dict
            gc.collect()
        elif self.mg_cfg.get("load_graphormer_checkpoint", False):
            print(f"Warning: MeshGraphormer checkpoint not found: {ckpt}")

        return model

    def _build_backbone(self):
        arch = self.runtime_args.arch

        if arch in ("hrnet", "hrnet-w64"):
            yaml_path = self._resolve_path(self.mg_cfg.get("hrnet_yaml"))
            checkpoint = self._resolve_path(self.mg_cfg.get("hrnet_checkpoint"))

            hrnet_cfg = hrnet_config.clone()
            if yaml_path and osp.isfile(yaml_path):
                hrnet_update_config(hrnet_cfg, yaml_path)
            else:
                hrnet_cfg = self._make_default_hrnet_config(arch)
                print(f"HRNet yaml not found, using built-in {arch} config.")

            if checkpoint and not osp.isfile(checkpoint):
                print(f"Warning: HRNet pretrained checkpoint not found: {checkpoint}")

            return get_cls_net_gridfeat(hrnet_cfg, pretrained=checkpoint or "")

        backbone = tv_models.__dict__[arch](pretrained=True)
        return torch.nn.Sequential(*list(backbone.children())[:-1])

    @staticmethod
    def _make_stage(num_modules, num_branches, num_blocks, num_channels, block):
        stage = CN(new_allowed=True)
        stage.NUM_MODULES = num_modules
        stage.NUM_BRANCHES = num_branches
        stage.NUM_BLOCKS = num_blocks
        stage.NUM_CHANNELS = num_channels
        stage.BLOCK = block
        stage.FUSE_METHOD = "SUM"
        return stage

    def _make_default_hrnet_config(self, arch):
        cfg = hrnet_config.clone()
        cfg.defrost()

        cfg.MODEL.NAME = "cls_hrnet"
        cfg.MODEL.NUM_CLASSES = 1000
        cfg.MODEL.EXTRA = CN(new_allowed=True)
        cfg.MODEL.EXTRA.PRETRAINED_LAYERS = ["*"]
        cfg.MODEL.EXTRA.STEM_INPLANES = 64
        cfg.MODEL.EXTRA.FINAL_CONV_KERNEL = 1
        cfg.MODEL.EXTRA.WITH_HEAD = True

        width = 64 if arch == "hrnet-w64" else 40

        cfg.MODEL.EXTRA.STAGE1 = self._make_stage(
            1, 1, [4], [64], "BOTTLENECK"
        )
        cfg.MODEL.EXTRA.STAGE2 = self._make_stage(
            1, 2, [4, 4], [width, width * 2], "BASIC"
        )
        cfg.MODEL.EXTRA.STAGE3 = self._make_stage(
            4, 3, [4, 4, 4], [width, width * 2, width * 4], "BASIC"
        )
        cfg.MODEL.EXTRA.STAGE4 = self._make_stage(
            3, 4, [4, 4, 4, 4], [width, width * 2, width * 4, width * 8], "BASIC"
        )

        cfg.freeze()
        return cfg

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        device = next(self.parameters()).device
        self.mano_model = self.mano_model.to(device)
        self.mesh_sampler.to(device)
        return module

    def forward(self, img, K=None):
        device = img.device
        self.mano_model = self.mano_model.to(device)
        self.mesh_sampler.to(device)

        pred_camera, _, _, pred_vertices = self.graphormer(
            img,
            self.mano_model,
            self.mesh_sampler,
            is_train=False,
        )

        pred_joints_rel = self.mano_model.get_3d_joints(pred_vertices)
        pred_joints_rel = pred_joints_rel - pred_joints_rel[:, 0:1, :]

        if pred_camera.dim() == 1:
            pred_camera = pred_camera.unsqueeze(0)

        root = pred_camera[:, :3].unsqueeze(1)
        return pred_joints_rel + root