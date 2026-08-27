import torch
import torch.nn as nn
from einops import rearrange
from timm.layers import DropPath


class DynamicAdjacency(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.theta = nn.Linear(channels, channels)
        self.phi = nn.Linear(channels, channels)

        self.scale = channels ** -0.5

    def forward(self, x):
        """
        x shape
        B C T V
        """

        B, C, T, V = x.shape

        # temporal pooling
        x_pool = x.mean(dim=2)  # B C V

        x_pool = x_pool.permute(0, 2, 1)  # B V C

        theta = self.theta(x_pool)
        phi = self.phi(x_pool)

        attn = torch.matmul(theta, phi.transpose(-1, -2))

        attn = attn * self.scale

        A_dyn = torch.softmax(attn, dim=-1)

        return A_dyn


class Gcn(nn.Module):
    def __init__(self, in_channels, out_channels, adj, is_multi_frame=False, use_dynamic_adjacency=True):
        super().__init__()

        self.register_buffer("adj_static", adj)

        self.kernel_size = adj.size(0)
        self.is_multi_frame = is_multi_frame
        self.use_dynamic_adjacency = use_dynamic_adjacency

        self.conv = nn.Conv2d(
            in_channels,
            out_channels * self.kernel_size,
            kernel_size=1
        )

        if self.use_dynamic_adjacency:
            self.dynamic_adj = DynamicAdjacency(in_channels)
            self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):

        """
        x
        B C T V
        """

        B, C, T, V = x.shape

        x_conv = self.conv(x)

        n, kc, t, v = x_conv.size()

        x_conv = x_conv.view(n, self.kernel_size, kc // self.kernel_size, t, v)

        # static adjacency
        A_static = self.adj_static.mean(0)  # V V

        if self.use_dynamic_adjacency:
            A_dyn = self.dynamic_adj(x)  # B V V
            A_final = A_static + self.alpha * A_dyn
        else:
            A_final = A_static.unsqueeze(0).expand(n, -1, -1)

        x = torch.einsum(
            'nkctv,nvw->nctw',
            x_conv,
            A_final
        )

        return x.contiguous()


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Mlp_ln(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.LayerNorm(hidden_features)
        )
        self.act = act_layer()
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_features, out_features),
            nn.LayerNorm(out_features)
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, length, frames, dim, tokens_dim, channels_dim, adj, drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, use_dynamic_adjacency=True):
        super().__init__()
        self.norm1 = norm_layer(length)
        self.gcn_1 = Gcn(dim, dim, adj, use_dynamic_adjacency=use_dynamic_adjacency)
        self.gcn_2 = Gcn(dim, dim, adj, use_dynamic_adjacency=use_dynamic_adjacency)
        self.adj = adj

        if frames == 1:
            self.mlp_1 = Mlp(length, tokens_dim, act_layer=act_layer, drop=drop)
        else:
            self.mlp_1 = Mlp_ln(length, tokens_dim, act_layer=act_layer, drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp_2 = Mlp(dim, channels_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = rearrange(x, 'b j c -> b c j')
        res = x
        x = self.norm1(x)
        x_gcn_1 = rearrange(x, 'b c j -> b c 1 j')
        x_gcn_1 = self.gcn_1(x_gcn_1)
        x_gcn_1 = rearrange(x_gcn_1, 'b c 1 j -> b c j')
        x = res + self.drop_path(self.mlp_1(x) + x_gcn_1)

        x = rearrange(x, 'b c j -> b j c')
        res = x
        x = self.norm2(x)
        x_gcn_2 = rearrange(x, 'b j c -> b c 1 j')
        x_gcn_2 = self.gcn_2(x_gcn_2)
        x_gcn_2 = rearrange(x_gcn_2, 'b c 1 j -> b j c')
        x = res + self.drop_path(self.mlp_2(x) + x_gcn_2)
        return x


class ContextAwareMix(nn.Module):
    def __init__(self, channel, adj, num_experts, use_dynamic_adjacency=True):
        super().__init__()
        self.num_experts = num_experts
        self.adj = adj
        self.experts = nn.ModuleList([
            Gcn(channel, channel, adj, use_dynamic_adjacency=use_dynamic_adjacency)
            for _ in range(num_experts)
        ])
        self.gate_net = nn.Sequential(
            nn.Linear(channel * 2, num_experts),
            nn.Softmax(dim=-1)
        )

    def forward(self, x, context):
        B, J, C = x.shape
        # 确保 context 是 (B, 1, C) 以便扩展
        if context.dim() == 2:
            context = context.unsqueeze(1)      # (B, 1, C)
        context_expanded = context.expand(-1, J, -1)
        gate_input = torch.cat([x, context_expanded], dim=-1)
        gate_weights = self.gate_net(gate_input)
        expert_outputs = []
        x_gcn = rearrange(x, 'b j c -> b c 1 j')
        for expert in self.experts:
            out = expert(x_gcn)
            out = rearrange(out, 'b c 1 j -> b j c')
            expert_outputs.append(out)
        combined = torch.stack(expert_outputs, dim=-1)
        gate_weights = gate_weights.unsqueeze(2)
        output = torch.sum(combined * gate_weights, dim=-1)
        return output


class EnhancedBlock(nn.Module):
    def __init__(self, length, frames, dim, tokens_dim, channels_dim, adj, drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, use_dynamic_adjacency=True):
        super().__init__()
        self.norm1 = norm_layer(length)
        self.gcn_1 = Gcn(dim, dim, adj, use_dynamic_adjacency=use_dynamic_adjacency)
        self.gcn_2 = Gcn(dim, dim, adj, use_dynamic_adjacency=use_dynamic_adjacency)
        self.adj = adj

        if frames == 1:
            self.mlp_1 = Mlp(length, tokens_dim, act_layer=act_layer, drop=drop)
        else:
            self.mlp_1 = Mlp_ln(length, tokens_dim, act_layer=act_layer, drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp_2 = Mlp(dim, channels_dim, act_layer=act_layer, drop=drop)

        self.context_modulate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x, context=None):
        x = rearrange(x, 'b j c -> b c j')
        res = x
        x = self.norm1(x)
        x_gcn_1 = rearrange(x, 'b c j -> b c 1 j')
        x_gcn_1 = self.gcn_1(x_gcn_1)
        x_gcn_1 = rearrange(x_gcn_1, 'b c 1 j -> b c j')
        if context is not None:
            # context shape: (B, C) 或 (B, 1, C)
            if context.dim() == 2:
                c_effect = self.context_modulate(context)          # (B, C)
                c_effect = c_effect.unsqueeze(-1)                  # (B, C, 1)
            else:
                c_effect = self.context_modulate(context.squeeze(1))  # (B, C) 然后 unsqueeze
                c_effect = c_effect.unsqueeze(-1)
            x_gcn_1 = x_gcn_1 * c_effect
        x = res + self.drop_path(self.mlp_1(x) + x_gcn_1)

        x = rearrange(x, 'b c j -> b j c')
        res = x
        x = self.norm2(x)
        x_gcn_2 = rearrange(x, 'b j c -> b c 1 j')
        x_gcn_2 = self.gcn_2(x_gcn_2)
        x_gcn_2 = rearrange(x_gcn_2, 'b c 1 j -> b j c')
        x = res + self.drop_path(self.mlp_2(x) + x_gcn_2)
        return x


class MultiLayerGCN(nn.Module):
    """简单的多层 GCN，支持堆叠层数实验"""

    def __init__(self, channel, adj, num_layers=1, use_dynamic_adjacency=True):
        super().__init__()
        self.num_layers = num_layers
        self.gcn_layers = nn.ModuleList([
            Gcn(channel, channel, adj, use_dynamic_adjacency=use_dynamic_adjacency)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        """
        Args:
            x: (B, J, C)
        Returns:
            out: (B, J, C)
        """
        x_gcn = rearrange(x, 'b j c -> b c 1 j')
        for gcn in self.gcn_layers:
            x_gcn = gcn(x_gcn)
        return rearrange(x_gcn, 'b c 1 j -> b j c')
