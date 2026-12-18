"""Convolutional block attention module for spatiotemporal feature tensors."""
import torch
from torch import nn


class ChannelAttention3D(nn.Module):
    """Learn channel weights from pooled spatiotemporal features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.pool_average = nn.AdaptiveAvgPool3d(1)
        self.pool_maximum = nn.AdaptiveMaxPool3d(1)
        self.reduce = nn.Conv3d(channels, hidden, kernel_size=1, bias=False)
        self.activation = nn.SiLU()
        self.expand = nn.Conv3d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        average = self.expand(self.activation(self.reduce(self.pool_average(value))))
        maximum = self.expand(self.activation(self.reduce(self.pool_maximum(value))))
        return torch.sigmoid(average + maximum)


class SpatialAttention3D(nn.Module):
    """Learn a joint time/space attention map."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.convolution = nn.Conv3d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        average = value.mean(dim=1, keepdim=True)
        maximum = value.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.convolution(torch.cat((average, maximum), dim=1)))


class CBAM3D(nn.Module):
    """Apply channel attention followed by spatiotemporal attention."""

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention3D(channels, reduction)
        self.spatial_attention = SpatialAttention3D(kernel_size)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value * self.channel_attention(value)
        return value * self.spatial_attention(value)
