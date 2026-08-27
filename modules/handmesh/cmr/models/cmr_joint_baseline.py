import os.path as osp
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from cmr.models.cmr_sg import CMR_SG
from utils.read import spiral_tramsform


class CMRJointBaseline(nn.Module):
    """CMR-SG adapted to predict 21 camera-space hand joints.

    CMR predicts a MANO mesh. This wrapper regresses joints from the mesh and
    learns a global root translation so that losses and metrics can be computed
    directly in the original camera coordinate system.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        cmr_cfg = cfg.model.get("cmr", {})
        root_dir = cfg.get("project_root", osp.abspath(osp.join(osp.dirname(__file__), "../..")))
        template_fp = cmr_cfg.get("template_fp", osp.join(root_dir, "template", "template.ply"))
        transform_fp = cmr_cfg.get("transform_fp", osp.join(root_dir, "template", "transform.pkl"))
        j_regressor_fp = cmr_cfg.get("j_regressor_fp", osp.join(root_dir, "template", "j_reg.npy"))

        args = SimpleNamespace(
            in_channels=cmr_cfg.get("in_channels", 3),
            out_channels=cmr_cfg.get("out_channels", [64, 128, 256, 512]),
            backbone=cmr_cfg.get("backbone", "ResNet18"),
            ds_factors=cmr_cfg.get("ds_factors", [2, 2, 2, 2]),
            seq_length=cmr_cfg.get("seq_length", [27, 27, 27, 27]),
            dilation=cmr_cfg.get("dilation", [1, 1, 1, 1]),
        )

        spiral_indices, _, up_transform, _ = spiral_tramsform(
            transform_fp,
            template_fp,
            args.ds_factors,
            args.seq_length,
            args.dilation,
        )
        self.cmr = CMR_SG(args, spiral_indices, up_transform)

        j_regressor = np.load(j_regressor_fp).astype(np.float32)
        self.register_buffer("j_regressor", torch.from_numpy(j_regressor))
        self.root_head = nn.Linear(self.cmr.latent_size[0], 3)

    def forward(self, img):
        out = self.cmr(img)
        mesh = out["mesh_pred"][0] if isinstance(out["mesh_pred"], list) else out["mesh_pred"]
        joints_rel = torch.einsum("jv,bvc->bjc", self.j_regressor, mesh)
        root = self.root_head(self.cmr.last_latent).unsqueeze(1)
        return joints_rel + root
