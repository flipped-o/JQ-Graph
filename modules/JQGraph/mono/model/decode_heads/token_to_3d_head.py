import torch
import torch.nn as nn


class TokenTo3DHead(nn.Module):
    """
    将 ViT token 转成关节特征
    """

    def __init__(
        self,
        token_dim=384,
        num_joints=21,
        num_heads=8,
        num_temporal_layers=2,
        dropout=0.1,
        max_seq_len=8,
        mode='attention',
    ):
        super().__init__()

        self.token_dim = token_dim
        self.num_joints = num_joints
        self.max_seq_len = max_seq_len
        self.mode = mode

        self.joint_pos = nn.Parameter(torch.randn(1, 1, num_joints, token_dim))
        nn.init.trunc_normal_(self.joint_pos, std=0.02)

        self.temporal_pos = nn.Parameter(torch.randn(1, max_seq_len, token_dim))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_temporal_layers,
        )

        if self.mode == 'pool_mlp':
            self.pool_norm = nn.LayerNorm(token_dim)
            self.joint_mapper = nn.Sequential(
                nn.Linear(token_dim, token_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(token_dim * 4, num_joints * token_dim),
                nn.Dropout(dropout),
            )
        else:
            self.norm_q = nn.LayerNorm(token_dim)
            self.norm_kv = nn.LayerNorm(token_dim)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=token_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.dropout_attn = nn.Dropout(dropout)
            self.norm_mlp = nn.LayerNorm(token_dim)
            self.mlp = nn.Sequential(
                nn.Linear(token_dim, token_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(token_dim * 4, token_dim),
                nn.Dropout(dropout),
            )
            self.joint_query = nn.Parameter(torch.randn(1, num_joints, token_dim))
            nn.init.trunc_normal_(self.joint_query, std=0.02)

    def forward(self, token_seq):
        B, T, N, D = token_seq.shape
        if D != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {D}")
        if T > self.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}")

        if self.mode == 'pool_mlp':
            pooled_token = token_seq.mean(dim=2)
            pooled_token = self.pool_norm(pooled_token)
            joint_feat = self.joint_mapper(pooled_token)
            joint_feat = joint_feat.reshape(B, T, self.num_joints, D)
        else:
            token_flat = token_seq.reshape(B * T, N, D)
            queries = self.joint_query.expand(B * T, -1, -1)
            q = self.norm_q(queries)
            kv = self.norm_kv(token_flat)
            attn_out, _ = self.cross_attn(q, kv, kv)
            joint_feat = queries + self.dropout_attn(attn_out)
            joint_feat = joint_feat + self.mlp(self.norm_mlp(joint_feat))
            joint_feat = joint_feat.reshape(B, T, self.num_joints, D)

        joint_feat = joint_feat + self.joint_pos

        joint_feat_t = joint_feat.permute(0, 2, 1, 3).reshape(B * self.num_joints, T, D)
        joint_feat_t = joint_feat_t + self.temporal_pos[:, :T, :]
        joint_feat_t = self.temporal_encoder(joint_feat_t)
        joint_feat = joint_feat_t.reshape(B, self.num_joints, T, D).permute(0, 2, 1, 3)
        return joint_feat
