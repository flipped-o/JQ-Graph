
import torch.nn as nn
class ReparamLargeKernelConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, large_kernel=9, small_kernel=3, groups=1):
        super().__init__()
        self.large = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, large_kernel,
                      padding=large_kernel // 2, groups=groups, bias=False),
            nn.BatchNorm1d(out_channels)
        )
        self.small = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, small_kernel,
                      padding=small_kernel // 2, groups=groups, bias=False),
            nn.BatchNorm1d(out_channels)
        )

    def forward(self, x):
        # x: [B, C, T]
        return self.large(x) + self.small(x)



class ModernTCNBlock(nn.Module):
    def __init__(self, channels, dff=512, large_kernel=9, small_kernel=3, drop=0.1):
        super().__init__()
        self.dw = ReparamLargeKernelConv1D(
            in_channels=channels,
            out_channels=channels,
            large_kernel=large_kernel,
            small_kernel=small_kernel,
            groups=channels  # depthwise
        )
        self.norm = nn.BatchNorm1d(channels)

        # 双路 FFN
        self.ffn_channel = nn.Sequential(
            nn.Conv1d(channels, dff, 1),
            nn.GELU(),
            nn.Conv1d(dff, channels, 1),
            nn.Dropout(drop)
        )
        self.ffn_temporal = nn.Sequential(
            nn.Conv1d(channels, dff, 3, padding=1, groups=1),
            nn.GELU(),
            nn.Conv1d(dff, channels, 3, padding=1, groups=1),
            nn.Dropout(drop)
        )

    def forward(self, x):
        # x: [B, T, C]
        x = x.transpose(1, 2)  # -> [B, C, T]
        residual = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.ffn_channel(x) + self.ffn_temporal(x)
        x = x + residual
        return x.transpose(1, 2)  # -> [B, T, C]


class ModernTCN(nn.Module):
    def __init__(self, frames, channel, large_kernel=9, small_kernel=3, dff=512, drop=0.1):
        super().__init__()
        self.tcn = ModernTCNBlock(
            channels=channel,
            dff=dff,
            large_kernel=large_kernel,
            small_kernel=small_kernel,
            drop=drop
        )

    def forward(self, x):
        # x: [B, T, C]
        return self.tcn(x)
