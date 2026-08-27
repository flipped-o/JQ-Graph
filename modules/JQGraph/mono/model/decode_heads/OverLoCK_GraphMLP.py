import torch
import torch
import torch.nn as nn
from functools import partial

from modules.JQGraph.mono.model.OverLoCK.gcn_mlp.Graph import Graph

from modules.JQGraph.mono.model.OverLoCK.gcn_mlp.GCN_MLP import (
    ContextAwareMix,
    MultiLayerGCN,
    Block,
    EnhancedBlock,
)
from modules.JQGraph.mono.model.OverLoCK.ModernTCN.ModernTCN import ModernTCN


def build_single_adj(num_nodes, edges, add_self_loop=True, normalize=True):
    adj = torch.zeros((num_nodes, num_nodes))
    for u, v in edges:
        adj[u, v] = 1
        adj[v, u] = 1
    if add_self_loop:
        adj.fill_diagonal_(1)
    if not normalize:
        return adj.unsqueeze(0)
    degree = adj.sum(dim=1)
    deg_inv_sqrt = torch.pow(degree, -0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    adj_norm = deg_inv_sqrt.view(-1, 1) * adj * deg_inv_sqrt.view(1, -1)
    return adj_norm.unsqueeze(0)


class OverLoCK_GraphMLP(nn.Module):
    """
    改进版 OverLoCK GraphMLP

    输入：
        joint_feat : (B, T, 21, D)

    输出：
        3D hand pose : (B, 21, 3)  默认（推理）
                      (B, T, 21, 3)  全时序（训练）
    """

    def __init__(
            self,
            input_dim=384,  # token特征维度
            frames=8,  # 输入帧数
            channel=256,  # GraphMLP通道数
            token_dim=128,
            d_hid=512,
            base_depth=2,  # spatiotemporal graph block数量
            focus_depth=2,  # focus block数量
            drop_rate=0.1,
            graph_mode='graph',
            mix_mode='context',
            use_dynamic_adjacency=True,
            gcn_layers=1
    ):
        super().__init__()

        self.frames = frames
        self.num_joints = 21
        self.channel = channel
        self.graph_mode = graph_mode
        self.mix_mode = mix_mode
        self.use_dynamic_adjacency = use_dynamic_adjacency

        # 输入特征投影
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, channel)
        )

        # Joint embedding
        self.joint_embed = nn.Parameter(
            torch.randn(1, 1, self.num_joints, channel)
        )
        nn.init.trunc_normal_(self.joint_embed, std=0.02)

        # Temporal embedding
        self.temporal_embed = nn.Parameter(
            torch.randn(1, self.frames, 1, channel)
        )
        nn.init.trunc_normal_(self.temporal_embed, std=0.02)

        # 运动特征投影
        self.motion_proj = nn.Linear(channel, channel)

        if self.graph_mode == 'manual':
            hand_edges = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (0, 9), (9, 10), (10, 11), (11, 12),
                (0, 13), (13, 14), (14, 15), (15, 16),
                (0, 17), (17, 18), (18, 19), (19, 20)
            ]
            single_adj = build_single_adj(self.num_joints, hand_edges, add_self_loop=True, normalize=True)
            self.A_single = nn.Parameter(single_adj, requires_grad=False)

            total_nodes = frames * self.num_joints
            spatial_adj_block = torch.block_diag(*[single_adj.squeeze(0) for _ in range(frames)])
            temporal_adj = torch.zeros((total_nodes, total_nodes))
            for t in range(frames - 1):
                for j in range(self.num_joints):
                    u = t * self.num_joints + j
                    v = (t + 1) * self.num_joints + j
                    temporal_adj[u, v] = 1
                    temporal_adj[v, u] = 1
            multi_frame_adj = spatial_adj_block + temporal_adj
            multi_frame_adj.fill_diagonal_(1)
            degree = multi_frame_adj.sum(dim=1)
            deg_inv_sqrt = torch.pow(degree, -0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
            multi_frame_adj_norm = deg_inv_sqrt.view(-1, 1) * multi_frame_adj * deg_inv_sqrt.view(1, -1)
            self.A_multi = nn.Parameter(multi_frame_adj_norm.unsqueeze(0), requires_grad=False)
        else:
            self.graph_multi = Graph('hand_21', 'spatial', pad=frames)
            self.graph_single = Graph('hand_21', 'spatial', pad=1)
            self.A_multi = nn.Parameter(torch.tensor(self.graph_multi.A, dtype=torch.float32), requires_grad=False)
            self.A_single = nn.Parameter(torch.tensor(self.graph_single.A, dtype=torch.float32), requires_grad=False)

        # 总节点数
        self.total_joints = frames * self.num_joints

        # Spatiotemporal Graph Blocks
        self.base_blocks = nn.ModuleList([
            Block(
                self.total_joints,
                frames,
                channel,
                token_dim,
                d_hid,
                self.A_multi,
                drop=drop_rate,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                use_dynamic_adjacency=use_dynamic_adjacency
            )
            for _ in range(base_depth)
        ])

        # Joint-level temporal modeling
        self.temporal_proj = nn.Linear(
            self.num_joints * channel,
            channel
        )

        # Temporal fusion
        self.temporal_fusion = ModernTCN(
            frames=frames,
            channel=channel,
            large_kernel=9,
            small_kernel=3,
            dff=d_hid,
            drop=drop_rate
        )

        # temporal self-attention
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=channel,
            num_heads=4,
            dropout=drop_rate,
            batch_first=True
        )

        if self.mix_mode == 'context':
            self.contmix = ContextAwareMix(
                channel,
                self.A_single,
                num_experts=4,
                use_dynamic_adjacency=use_dynamic_adjacency
            )
            self.cont_gcn = None
        else:
            self.contmix = None
            self.cont_gcn = MultiLayerGCN(
                channel,
                self.A_single,
                num_layers=gcn_layers,
                use_dynamic_adjacency=use_dynamic_adjacency
            )

        # Focus refinement blocks
        self.focus_blocks = nn.ModuleList([
            EnhancedBlock(
                21,
                1,
                channel,
                token_dim,
                d_hid,
                self.A_single,
                drop=drop_rate,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                use_dynamic_adjacency=use_dynamic_adjacency
            )
            for _ in range(focus_depth)
        ])

        # 全局上下文提取
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.context_prior = nn.Sequential(
            nn.LayerNorm(channel),
            nn.Linear(channel, channel),
            nn.GELU()
        )
        self.head = nn.Linear(channel, 3)

    def forward(self, joint_feat, return_full_sequence=True):
        """
        新增参数：
            return_full_sequence: False=输出最后一帧 (B,21,3) | True=输出全时序 (B,T,21,3)
        """
        # joint_feat shape: (B,T,J,D)
        B, T, J, D = joint_feat.shape

        # 维度校验
        if J != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {J}")
        if T != self.frames:
            raise ValueError(f"Input frames {T} != model frames {self.frames}")

        # 输入检查
        assert not torch.isnan(joint_feat).any(), "Input contains NaN values!"
        assert not torch.isinf(joint_feat).any(), "Input contains Inf values!"

        # Step1: 输入投影 + 嵌入
        x = self.input_proj(joint_feat)
        x = x + self.joint_embed
        x = x + self.temporal_embed

        # Step2: 速度特征
        velocity = x[:, 1:] - x[:, :-1]
        velocity = torch.cat([torch.zeros_like(velocity[:, 0:1]), velocity], dim=1)
        velocity = self.motion_proj(velocity)
        x = x + velocity

        # Step3: 时空图推理
        x = x.reshape(B, T * J, self.channel)
        for block in self.base_blocks:
            x = block(x)
        x = x.reshape(B, T, J, self.channel)

        # Step4: 关节级时序建模
        x_temporal = x.reshape(B, T, J * self.channel)
        x_temporal = self.temporal_proj(x_temporal)

        # Step5: 时序融合 + 自注意力
        timed_feat = self.temporal_fusion(x_temporal)
        attn_feat, _ = self.temporal_attention(timed_feat, timed_feat, timed_feat)
        timed_feat = timed_feat + attn_feat
        x = x + timed_feat.unsqueeze(2)

        # Step6: 全局上下文
        x_flat = x.reshape(B, -1, self.channel)
        global_feat = self.global_pool(x_flat.transpose(1, 2)).squeeze(-1)
        context_weights = self.context_prior(global_feat).view(B, 1, self.channel)

        # 逐帧输出
        full_sequence_output = []
        for t in range(T):
            frame_feat = x[:, t, :, :]
            if self.contmix is not None:
                dynamic_feat = self.contmix(frame_feat, context_weights)
            else:
                dynamic_feat = self.cont_gcn(frame_feat)
            for block in self.focus_blocks:
                dynamic_feat = block(dynamic_feat, context_weights)
            frame_output = self.head(dynamic_feat)
            full_sequence_output.append(frame_output)

        # 拼接全时序结果 (B, T, 21, 3)
        full_sequence_output = torch.stack(full_sequence_output, dim=1)

        # 默认取最后一帧
        if return_full_sequence:
            return full_sequence_output
        else:
            return full_sequence_output[:, -1, :, :]
