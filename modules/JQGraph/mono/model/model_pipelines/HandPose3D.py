import os
import torch
import torch.nn as nn
import logging

from ....mono.model.backbones.ViT_DINO_reg import vit_small_reg
from ....mono.model.decode_heads.token_to_3d_head import TokenTo3DHead
from ....mono.model.decode_heads.OverLoCK_GraphMLP import OverLoCK_GraphMLP
from ....mono.utils.ablation_profiles import PROJECT_ROOT, resolve_ablation_profile

logger = logging.getLogger(__name__)


class HandPose3D(nn.Module):
    """
    3D 手姿态主模型
    """

    def __init__(self, cfg):
        super().__init__()

        model_cfg = getattr(cfg, 'model', None)
        backbone_cfg = getattr(model_cfg, 'backbone', {}) if model_cfg else {}
        sequence_length = getattr(model_cfg, 'sequence_length', 8) if model_cfg else 8
        self.ablation = resolve_ablation_profile(cfg.get('ablation', {}))
        token_mode = self.ablation['token_mode']
        graph_mode = self.ablation['graph_mode']
        mix_mode = self.ablation['mix_mode']
        use_dynamic_adjacency = self.ablation['use_dynamic_adjacency']
        gcn_layers = self.ablation['gcn_layers']

        self.encoder = vit_small_reg(**backbone_cfg)

        token_dim = self.encoder.embed_dim
        self.token_to_joint = TokenTo3DHead(
            token_dim=token_dim,
            num_joints=21,
            num_heads=8,
            num_temporal_layers=2,
            max_seq_len=sequence_length,
            mode=token_mode
        )

        self.pose_3d = OverLoCK_GraphMLP(
            input_dim=token_dim,
            frames=sequence_length,
            channel=256,
            token_dim=128,
            d_hid=512,
            base_depth=2,
            focus_depth=2,
            drop_rate=0.1,
            graph_mode=graph_mode,
            mix_mode=mix_mode,
            use_dynamic_adjacency=use_dynamic_adjacency,
            gcn_layers=gcn_layers
        )

        self.sequence_length = sequence_length
        self.load_strategy = getattr(model_cfg, 'load_strategy', 'auto') if model_cfg else 'auto'
        self.use_ablation_checkpoint = bool(cfg.get('use_ablation_checkpoint', False))
        self.require_pretrained_checkpoint = bool(cfg.get('require_pretrained_checkpoint', False))
        self.require_full_pretrained_checkpoint = bool(cfg.get('require_full_pretrained_checkpoint', False))

        load_path = getattr(cfg, 'load_from', None)
        if load_path and not str(load_path).startswith('http'):
            local_backbone = PROJECT_ROOT / 'metric_depth_vit_small_800k.pth'
            if not os.path.isfile(str(load_path)) and local_backbone.is_file():
                load_path = str(local_backbone)
        self._load_pretrained(load_path)

        self._apply_finetune_last_quarter()

    def _apply_finetune_last_quarter(self):
        encoder = self.encoder
        total_layers = encoder.n_blocks
        k = max(1, total_layers // 4)

        for param in encoder.parameters():
            param.requires_grad = False

        if encoder.chunked_blocks:
            block_idx = 0
            for chunk in encoder.blocks:
                for blk in chunk:
                    if block_idx >= total_layers - k:
                        for param in blk.parameters():
                            param.requires_grad = True
                    block_idx += 1
        else:
            for i in range(total_layers - k, total_layers):
                for param in encoder.blocks[i].parameters():
                    param.requires_grad = True

        for param in encoder.norm.parameters():
            param.requires_grad = True

        logger.info(
            f"Applied fine-tune last quarter strategy: "
            f"freezing first {total_layers - k} layers, fine-tuning last {k} layers "
            f"({k}/{total_layers}) of ViT backbone"
        )

    def _load_pretrained(self, weight_path):
        if weight_path is None:
            if self.require_pretrained_checkpoint:
                raise RuntimeError('必须加载预训练权重，但 cfg.load_from 为空')
            return

        try:
            state_dict = torch.load(weight_path, map_location="cpu")
        except Exception as e:
            if self.use_ablation_checkpoint or self.require_pretrained_checkpoint:
                raise RuntimeError(f'预训练权重无法读取: {weight_path}') from e
            logger.warning(f"Failed to load checkpoint {weight_path}: {e}")
            return

        if isinstance(state_dict, dict):
            state_dict = state_dict.get(
                "model",
                state_dict.get("model_state_dict", state_dict.get("state_dict", state_dict)),
            )

        full_state = {}
        encoder_fallback_state = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                k = k[7:]
            if k.startswith('depth_model.encoder.'):
                encoder_fallback_state[k.replace('depth_model.encoder.', '')] = v
            elif k.startswith('backbone.'):
                encoder_fallback_state[k.replace('backbone.', '')] = v
            else:
                full_state[k] = v

        model_state = self.state_dict()
        compatible = {
            k: v
            for k, v in full_state.items()
            if k in model_state and tuple(model_state[k].shape) == tuple(v.shape)
        }
        shape_mismatch = [
            k for k, v in full_state.items()
            if k in model_state and tuple(model_state[k].shape) != tuple(v.shape)
        ]
        missing_keys = [k for k in model_state.keys() if k not in compatible]
        unexpected_keys = [k for k in full_state.keys() if k not in model_state]

        if self.require_full_pretrained_checkpoint:
            if missing_keys or unexpected_keys or shape_mismatch:
                raise RuntimeError(
                    f'JQGraph 完整权重未完全匹配: {weight_path}, '
                    f'compatible={len(compatible)}/{len(model_state)}, '
                    f'missing={len(missing_keys)}, unexpected={len(unexpected_keys)}, '
                    f'shape_mismatch={len(shape_mismatch)}'
                )

        if compatible:
            result = self.load_state_dict(compatible, strict=False)
            print(
                f"Loaded checkpoint: {weight_path}, compatible={len(compatible)}/{len(model_state)}, "
                f"missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}"
            )
            logger.info(
                f"Loaded checkpoint {weight_path}, compatible={len(compatible)}/{len(model_state)}, "
                f"missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}"
            )
            return

        if encoder_fallback_state:
            encoder_model_state = self.encoder.state_dict()
            encoder_compatible = {
                k: v
                for k, v in encoder_fallback_state.items()
                if k in encoder_model_state and tuple(encoder_model_state[k].shape) == tuple(v.shape)
            }
            result = self.encoder.load_state_dict(encoder_compatible, strict=False)
            if not encoder_compatible:
                if self.require_pretrained_checkpoint:
                    raise RuntimeError(f'预训练权重没有任何可兼容的 encoder 参数: {weight_path}')
                logger.warning(f'Checkpoint has no compatible keys: {weight_path}')
                return
            print(
                f'Loaded backbone checkpoint: {weight_path}, compatible={len(encoder_compatible)}, '
                f'missing={len(result.missing_keys)}'
            )
            logger.info(
                f'Loaded backbone checkpoint {weight_path}, compatible={len(encoder_compatible)}, '
                f'missing={len(result.missing_keys)}'
            )
            return

        if self.require_pretrained_checkpoint:
            raise RuntimeError(f'预训练权重没有任何可兼容的模型参数: {weight_path}')
        logger.warning(f"Checkpoint has no compatible keys: {weight_path}")

    def forward(self, rgb_seq, return_full_sequence=True):
        B, T, C, H, W = rgb_seq.shape

        if T != self.sequence_length:
            raise ValueError(f"Expected sequence length {self.sequence_length}, got {T}")

        assert not torch.isnan(rgb_seq).any(), "Input RGB sequence contains NaN values!"
        assert not torch.isinf(rgb_seq).any(), "Input RGB sequence contains Inf values!"
        assert rgb_seq.device == next(self.parameters()).device, "Input device mismatch!"

        rgb_flat = rgb_seq.view(B * T, C, H, W)
        tokens = self.encoder(rgb_flat, return_tokens=True)

        num_reg = getattr(self.encoder, 'num_register_tokens', 0)
        tokens = tokens[:, 1 + num_reg:, :]

        _, N, D = tokens.shape
        tokens = tokens.view(B, T, N, D).contiguous()

        joint_feat = self.token_to_joint(tokens)
        output = self.pose_3d(joint_feat, return_full_sequence=return_full_sequence)

        return output
