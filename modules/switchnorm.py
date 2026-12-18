"""Switchable instance/layer normalization used by the 3-D convolutional model."""
import torch
from torch import nn


class SwitchNorm3d(nn.Module):
    """Blend instance and layer statistics with learnable normalized weights."""

    def __init__(self, num_features: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_features, 1, 1, 1))
        self.offset = nn.Parameter(torch.zeros(1, num_features, 1, 1, 1))
        self.mean_weight = nn.Parameter(torch.ones(2))
        self.var_weight = nn.Parameter(torch.ones(2))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 5:
            raise ValueError(f"Expected a 5-D tensor, got {value.ndim}-D input")
        batch, channels, time, height, width = value.shape
        flattened = value.reshape(batch, channels, -1)
        mean_instance = flattened.mean(dim=-1, keepdim=True)
        variance_instance = flattened.var(dim=-1, keepdim=True, unbiased=False)
        mean_layer = mean_instance.mean(dim=1, keepdim=True)
        second_moment = variance_instance + mean_instance.square()
        variance_layer = second_moment.mean(dim=1, keepdim=True) - mean_layer.square()

        mean_weights = self.mean_weight.softmax(dim=0)
        variance_weights = self.var_weight.softmax(dim=0)
        mean = mean_weights[0] * mean_instance + mean_weights[1] * mean_layer
        variance = variance_weights[0] * variance_instance + variance_weights[1] * variance_layer
        normalized = (flattened - mean) * torch.rsqrt(variance.clamp_min(0.0) + self.eps)
        normalized = normalized.reshape(batch, channels, time, height, width)
        return normalized * self.weight + self.offset
